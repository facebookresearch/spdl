# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
import sys
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Sequence,
)
from concurrent.futures import Executor
from fractions import Fraction
from typing import Any, Generic, Never, overload, TYPE_CHECKING, TypeVar

from spdl._internal import log_api_usage_once
from spdl.pipeline._bg_task import BackgroundTaskFactory
from spdl.pipeline._components import (
    _QueueFactory,
    StageInfo,
    TaskHook,
    ThreadOutputQueue,
)
from spdl.pipeline.defs import (
    _MainProcess,
    _PipeType,
    _TPipeInputs,
    Aggregate,
    AggregateConfig,
    Aggregator,
    Disaggregate,
    DisaggregateConfig,
    InterpreterPoolExecutorConfig,
    PathVariants,
    PathVariantsConfig,
    Pipe,
    PipeConfig,
    PipelineConfig,
    PlacementConfig,
    ProcessPoolExecutorConfig,
    SinkConfig,
    SourceConfig,
)

from ._build import build_pipeline
from ._pipeline import Pipeline

__all__ = [
    "PipelineBuilder",
]

_LG: logging.Logger = logging.getLogger(__name__)

# TODO: Revisit this split after the checker moves to Python 3.14;
# keep Python 3.11/3.12 runtime compatibility when merging the declarations.
if TYPE_CHECKING:
    T = TypeVar("T", default=Any)
    U = TypeVar("U", default=Any)
else:
    T = TypeVar("T")
    U = TypeVar("U")
T_ = TypeVar("T_")
U_ = TypeVar("U_")


def _has_ordered_pipe(cfg: object) -> bool:
    """Whether ``cfg`` is (or, for path-variants, contains) an ``output_order="input"`` pipe.

    Recurses into :py:class:`~spdl.pipeline.defs.PathVariantsConfig` branches: those stages run
    inside the region worker too, so an input-ordered pipe nested in a branch is just as invalid
    as a top-level one (global input order cannot be preserved across the pool's workers).
    """
    if isinstance(cfg, PipeConfig):
        return cfg._type is _PipeType.OrderedPipe
    if isinstance(cfg, PathVariantsConfig):
        return any(_has_ordered_pipe(s) for path in cfg.paths for s in path)
    return False


def _validate_buffer_size(buffer_size: int) -> None:
    """Reject a ``buffer_size`` that cannot form a transfer."""
    if buffer_size < 1:
        raise ValueError(
            f"`buffer_size` must be a positive integer. Got: {buffer_size}."
        )


def _validate_executor_regions(
    pipes: Sequence[
        PipeConfig
        | AggregateConfig
        | DisaggregateConfig
        | PathVariantsConfig
        | PlacementConfig
    ],
) -> None:
    """Validate the :py:meth:`PipelineBuilder.to` region markers in ``pipes``.

    Stateless scan (a pipeline starts on the main process). Rejects: a subinterpreter region on
    Python < 3.14; a stage using ``output_order="input"`` inside a region (including one nested
    in a ``path_variants`` branch, since order cannot be preserved across independent workers); an
    empty region (a ``.to(...)`` marker with no stages before the next marker/sink); a region
    left open at the sink; and an invalid ``buffer_size``.
    """
    in_region = False
    region_has_stage = False
    target: ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig | _MainProcess = (
        _MainProcess()
    )
    for p in pipes:
        if isinstance(p, PlacementConfig):
            # A non-main region that opened but never received a stage does nothing; reject it
            # rather than silently dropping it (usually a stray or duplicated ``.to(...)``).
            # Adjacent *non-empty* regions with different targets remain valid.
            if in_region and not region_has_stage:
                raise ValueError(
                    "An empty `to(...)` region has no stages. Add stages before the next "
                    "`.to(...)`, or remove the redundant marker."
                )
            if p.arena is not None and (
                isinstance(target, InterpreterPoolExecutorConfig)
                or isinstance(p.target, InterpreterPoolExecutorConfig)
                or not (
                    isinstance(target, ProcessPoolExecutorConfig)
                    or isinstance(p.target, ProcessPoolExecutorConfig)
                )
            ):
                raise ValueError("Arena transport requires a process-region boundary")
            target = p.target
            in_region = not isinstance(target, _MainProcess)
            region_has_stage = False
            _validate_buffer_size(p.buffer_size)
            if isinstance(
                target, InterpreterPoolExecutorConfig
            ) and sys.version_info < (3, 14):
                raise RuntimeError(
                    "A subinterpreter region (`to(InterpreterPoolExecutorConfig(...))`) requires "
                    "Python 3.14 or later. Current version: "
                    f"{sys.version_info.major}.{sys.version_info.minor}"
                )
        elif in_region:
            region_has_stage = True
            if _has_ordered_pipe(p):
                raise ValueError(
                    "A stage with `output_order='input'` cannot run inside a `to()` region: "
                    "input order cannot be preserved across the region's independent workers."
                )
    if in_region and not region_has_stage:
        raise ValueError(
            "An empty `to(...)` region has no stages. Add stages before closing it, or remove "
            "the redundant marker."
        )
    if in_region:
        raise ValueError(
            "A `to()` execution region must be closed with `to(MAIN_PROCESS)` before "
            "`add_sink()`. The sink always runs in the main process."
        )


################################################################################
# Builder
################################################################################


class PipelineBuilder(Generic[T, U]):
    """Build :py:class:`Pipeline` object.

    Unparameterized builders retain dynamic input and output types. Explicit
    ``PipelineBuilder[Source, Output]`` specialization declares boundary types;
    it does not statically compose a heterogeneous stage graph.

    .. note::

       ``PipelineBuilder`` supports only chain of operations.
       If you need to build a pipeline composed of multiple sub-pipelines,
       use :py:class:`~spdl.pipeline.defs.PipelineConfig`.

    .. seealso::

       :ref:`intro`
          Explains the basic usage of ``PipelineBuilder`` and ``Pipeline``.

       :ref:`pipeline-caveats`
          Lists known anti-patterns that can cause a deadlock.

       :ref:`pipeline-parallelism`
          Covers how to switch (or combine) multi-threading and
          multi-processing in detail.

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline that
          ``PipelineBuilder`` does not support.
    """

    def __init__(self) -> None:
        log_api_usage_once("spdl.pipeline.PipelineBuilder")

        self._src: SourceConfig[T] | None = None
        self._process_args: list[
            PipeConfig
            | AggregateConfig
            | DisaggregateConfig
            | PathVariantsConfig
            | PlacementConfig
        ] = []
        self._sink: SinkConfig[U] | None = None

    def add_source(
        self,
        source: Iterable[T] | AsyncIterable[T],
        *,
        continuous: bool = False,
    ) -> "PipelineBuilder[T, U]":
        """Attach an iterator to the source buffer.

        .. versionchanged:: 0.8.0
           Synchronous sources are iterated on a dedicated thread instead of
           dispatching each item through the pipeline's executor.
           Asynchronous iterators are explicitly closed when their iteration ends.

        Args:
            source: An iterator that generates data. Synchronous iterators run on a
                dedicated thread, so blocking iteration does not block the pipeline's
                event loop. A blocked iterator cannot be interrupted. Pipeline shutdown
                remains responsive, but the non-daemon source thread keeps the
                interpreter alive until the iterator returns.

                The pipeline manages each active iterator; a separate source iterable
                remains owned by the caller. It awaits ``aclose()`` on asynchronous
                iterators at exhaustion, early termination, or cancellation, and calls
                ``close()`` on synchronous iterators at early termination. If the source
                returns itself as its iterator, this closes the source itself.

                Iterator cleanup can finish while downstream stages still process queued
                items. Yielded items must remain valid after iterator cleanup. Keep any
                separate owner of their storage open until downstream processing and
                consumption finish. Asynchronous cleanup must terminate; repeated
                cancellation waits for it to finish.

            continuous: If ``True``, the source continuously re-iterates,
                injecting a sentinel object representing an epoch boundary
                between iterations. This enables multi-epoch pipeline reuse
                without rebuilding. Use :py:func:`is_epoch_end` to detect
                epoch boundaries in custom merge operations if needed;
                regular pipe stage functions do not need to handle it.
                Distinct asynchronous iterators are closed at each epoch boundary.
                A source that returns itself as its iterator is closed only at shutdown.
        """
        if self._src is not None:
            raise ValueError("Source already set.")

        self._src = SourceConfig(source, continuous=continuous)
        return self

    @overload
    def pipe(
        self,
        op: Callable[[T_], AsyncIterator[U_]],
        /,
        *,
        concurrency: int = ...,
        executor: Executor | None = ...,
        name: str | None = ...,
        output_order: str = ...,
        max_failures: int | Fraction | None = ...,
    ) -> "PipelineBuilder[T, U]": ...

    @overload
    def pipe(
        self,
        op: Callable[[T_], Awaitable[U_]],
        /,
        *,
        concurrency: int = ...,
        executor: Executor | None = ...,
        name: str | None = ...,
        output_order: str = ...,
        max_failures: int | Fraction | None = ...,
    ) -> "PipelineBuilder[T, U]": ...

    @overload
    def pipe(
        self,
        op: Callable[[T_], Iterator[U_]],
        /,
        *,
        concurrency: int = ...,
        executor: Executor | None = ...,
        name: str | None = ...,
        output_order: str = ...,
        max_failures: int | Fraction | None = ...,
    ) -> "PipelineBuilder[T, U]": ...

    @overload
    def pipe(
        self,
        op: Callable[[T_], U_],
        /,
        *,
        concurrency: int = ...,
        executor: Executor | None = ...,
        name: str | None = ...,
        output_order: str = ...,
        max_failures: int | Fraction | None = ...,
    ) -> "PipelineBuilder[T, U]": ...

    @overload
    def pipe(
        self,
        op: _TPipeInputs[T_, U_],
        /,
        *,
        concurrency: int = ...,
        executor: Executor | None = ...,
        name: str | None = ...,
        output_order: str = ...,
        max_failures: int | Fraction | None = ...,
    ) -> "PipelineBuilder[T, U]": ...

    def pipe(
        self,
        op: _TPipeInputs[Never, object],
        /,
        *,
        concurrency: int = 1,
        executor: Executor | None = None,
        name: str | None = None,
        output_order: str = "completion",
        max_failures: int | Fraction | None = None,
    ) -> "PipelineBuilder[T, U]":
        """Apply an operation to items in the pipeline.

        Args:
            op: A function, callable or container with ``__getitem__`` method
                (such as dict, list and tuple).
                If it's function or callable, it is inovked with the input from the input queue.
                If it's container type, the input is passed to ``__getitem__`` method.

                The function or callable must take exactly one argument, which is the output
                from the upstream. If passing around multiple objects, take
                them as a tuple or use :py:class:`~dataclasses.dataclass` and
                define a custom protocol.

                If the result of applying ``op`` to an input item is ``None``,
                the pipeline skips absorb the result and it won't be propagated to
                the downstream stages.

                Optionally, the op can be a generator function, async function or
                async generator function.

                If ``op`` is (async) generator, the items yielded are put in the output
                queue separately.

                .. warning::

                   If ``op`` is synchronous geneartor, and ``executor`` is an instance of
                   :py:class:`concurrent.futures.ProcessPoolExecutor`, the output items
                   are not put in the output queue until the generator is exhausted.

                   Async generator, or synchronous generator without ``ProcessPoolExecutor``
                   does not have this issue, and the yielded items are put in the output
                   queue immediately.

                .. tip::

                   When passing an async op, make sure that the op does not call sync
                   function inside.
                   If calling a sync function, use :py:meth:`asyncio.loop.run_in_executor`
                   or :py:func:`asyncio.to_thread` to delegate the execution to the thread pool.

            concurrency: The maximum number of async tasks executed concurrently.
            executor: A custom executor object to be used to convert the synchronous operation
                into asynchronous one. If ``None``, the default executor is used.

                If ``op`` is async, the op still runs as a coroutine on the event loop,
                and the executor becomes the stage's executor: the op runs its
                synchronous work there by calling
                :py:func:`~spdl.pipeline.run_in_stage_executor`. The executor is visible
                only to the tasks of this stage. ``concurrency`` keeps its meaning, the
                number of items in flight in the stage, while the executor's
                ``max_workers`` bounds how many of their synchronous calls run at once.
                Without an executor, :py:func:`~spdl.pipeline.run_in_stage_executor`
                runs on the event loop's default executor (the pipeline's thread pool).

                Inside a ``.to()`` region, the same per-worker pool rules apply as for a
                synchronous stage. In a production data loader whose per-batch work (a
                cache read, a transform and the collation) ran in one async stage around
                an awaited fetch, removing the stage's dedicated 1-thread executor, so
                that the work ran on the worker's shared pool, made the loader about
                9.6% slower.

                Inside a :py:meth:`~spdl.pipeline.PipelineBuilder.to` worker region,
                each worker builds its own copy of the executor: a
                :py:class:`~concurrent.futures.ThreadPoolExecutor` (or, on Python 3.14+,
                an ``InterpreterPoolExecutor``) becomes a dedicated pool with the same
                ``max_workers`` in every worker, created on first use and shut down when
                the worker exits. Stages given the same executor object share one pool
                per worker, and such a stage does not count toward the size of the
                worker's shared thread pool. The executor must be freshly constructed
                (no work submitted); other executor types raise an error when the
                pipeline is built.

                A dedicated pool is worth trying when synchronous work in an async
                stage, or a CPU-heavy stage, competes with other stages for the shared
                pool and you have measured that this costs time; see
                :ref:`dedicated-stage-threads`. It can also cut page faults and memory
                in a stage that allocates and frees large per-item or per-batch
                buffers, because the stage then reuses the memory its previous call
                freed; see :ref:`jemalloc-thread-pools`.

                .. versionchanged:: 0.9.0
                   Inside a ``.to()`` worker region, the stage runs on a dedicated pool built
                   from this executor in each worker. Previously the executor was ignored there
                   and the stage ran on the worker's shared thread pool.

                .. versionchanged:: 0.9.0
                   An async op accepts an ``executor`` and makes it available through
                   :py:func:`~spdl.pipeline.run_in_stage_executor`. Previously this was
                   an error.
            name: The name (prefix) to give to the task.
            output_order: If ``"completion"`` (default), the items are put to output queue
                in the order their process is completed.
                If ``"input"``, then the items are put to output queue in the order given
                in the input queue.

            max_failures: The maximnum number (int) or rate (Fraction) of failures allowed
                before the pipe operation is considered failure and the whole Pipeline is
                shutdown.
                When an int is provided, it specifies the maximum count of failures.
                When a Fraction is provided (e.g., Fraction(1, 10) for 10%), it specifies
                the maximum failure rate (failures / invocations).
                This overrides the value provided to the :py:meth:`~PipelineBuilder.build`
                method.
        """
        self._process_args.append(
            Pipe(
                op,
                concurrency=concurrency,
                executor=executor,
                name=name,
                output_order=output_order,
                max_failures=max_failures,
            )
        )
        return self

    def aggregate(
        self,
        input: int | Aggregator,
        /,
        *,
        drop_last: bool = False,
    ) -> "PipelineBuilder[T, U]":
        """Buffer the items in the pipeline.

        Args:
            input: Either an integer specifying the number of items to buffer, or an
                :py:class:`~spdl.pipeline.defs.Aggregator` instance for custom aggregation
                logic.

                - If ``int``: Buffers that many items before emitting.
                  It uses :py:class:`~spdl.pipeline.defs.Collate` aggregator class.
                - If :py:class:`~spdl.pipeline.defs.Aggregator`: Custom aggregation using
                  the :py:meth:`~Aggregator.accumulate` and :py:meth:`~Aggregator.flush`
                  methods.

            drop_last: Drop the last aggregation if incomplete.
                - When ``drop_last=False`` (default): Calls :py:meth:`~Aggregator.flush`
                  at EOF
                - When ``drop_last=True``: Does NOT call :py:meth:`~Aggregator.flush`,
                  dropping incomplete batches
        """
        self._process_args.append(Aggregate(input, drop_last=drop_last))
        return self

    def disaggregate(self) -> "PipelineBuilder[T, U]":
        """Disaggregate the items in the pipeline."""
        self._process_args.append(Disaggregate())
        return self

    def to(
        self,
        target: "ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig | _MainProcess",
        /,
        *,
        buffer_size: int = 1,
        arena: object | None = None,
        background_tasks: Sequence[BackgroundTaskFactory] | None = None,
    ) -> "PipelineBuilder[T, U]":
        """**[Experimental]** Designate where the subsequent stages execute.

        .. versionadded:: 0.6.0

        .. versionadded:: 0.7.0
           The ``buffer_size`` argument.

        .. versionadded:: 0.9.0
           The ``arena`` and ``background_tasks`` arguments.

        .. versionchanged:: 0.9.0
           A stage's thread / interpreter pool ``executor`` is honored inside the region,
           as a dedicated pool in each worker. Other executor types are rejected when the
           pipeline is built.

        Opens (or closes) an *execution region*: every stage added after this call runs on
        ``target`` until the next :py:meth:`to`. A pipeline starts on the main process, so a
        region is opened by ``to(ProcessPoolExecutorConfig(...))`` or ``to(InterpreterPoolExecutorConfig(...))``
        and closed by ``to(MAIN_PROCESS)``. The stages inside a region are fused into one nested
        pipeline that runs together in a worker process (or subinterpreter), so the value handed
        from one stage to the next stays in the worker — it is **not** copied back to the main
        process between stages and need not be picklable. Only the region's inputs and outputs
        cross the boundary.

        Unlike passing ``executor=`` to individual :py:meth:`pipe` calls, a region also carries
        :py:meth:`aggregate`, :py:meth:`disaggregate`, and :py:meth:`path_variants` stages into
        the worker, and gives the worker-pool configuration a single home.

        Sync stages inside a region run on the worker's shared thread pool, sized by their
        ``concurrency``. A stage given ``executor=ThreadPoolExecutor(n)`` instead runs on a
        dedicated pool of ``n`` threads that each worker builds for it (stages sharing one
        executor object share one pool per worker), and is left out of the shared pool's
        size. See the ``executor`` argument of :py:meth:`pipe`.

        Each stage's ``concurrency`` applies *within each worker*, so a stage's
        effective concurrency across the pool is ``concurrency × max_workers``. For
        example, ``pipe(op, concurrency=2)`` in a pool with ``max_workers=4`` runs
        up to 8 invocations of ``op`` at once. Size each stage's ``concurrency``
        together with ``max_workers`` to stay within your CPU budget.

        Args:
            target: Where the following stages run.

                - :py:class:`~spdl.pipeline.defs.ProcessPoolExecutorConfig` — a pool of worker processes.
                - :py:class:`~spdl.pipeline.defs.InterpreterPoolExecutorConfig` — a pool of subinterpreters
                  (Python 3.14+; the region's ops must avoid NumPy/PyTorch, which cannot be
                  imported in a subinterpreter).
                - :py:data:`~spdl.pipeline.defs.MAIN_PROCESS` — close the current region; the
                  following stages run in the main process.

                A live :py:class:`~concurrent.futures.Executor` is **not** accepted — pass a spec
                so the pipeline stays expressible as static config. To run a single stage on a
                custom executor, use ``pipe(executor=...)`` instead.

            arena: A caller-owned transport object, or a sequence with one
                independent object per worker. Custom backend endpoints conform to
                :py:class:`~spdl.pipeline.ArenaProtocol` structurally; protocol
                imports or payload lifetime anchors are not required. None retains
                ordinary IPC. For one worker::

                    arena = SharedMemorySegmentPool(65536, 8)
                    pipeline = (PipelineBuilder().add_source(items)
                        .to(ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn"))
                        .pipe(collate).to(MAIN_PROCESS, arena=arena)
                        .add_sink(2).build(num_threads=3))
                    try:
                        with pipeline.auto_stop():
                            for item in pipeline.get_iterator():
                                consume(item)
                    finally:
                        arena.close()
                        arena.unlink()

                For N workers, create N independent objects explicitly. The
                sequence is snapshotted; there is no factory or implicit cloning.
                Use distinct ingress and egress objects. An arena-bearing marker
                between adjacent process regions is rejected: close the first
                region with MAIN_PROCESS and its output objects, then open the
                next with separate input objects. Structural custom backends
                retain responsibility for their concurrency/cancellation contract.

                The pipeline borrows these objects and never closes/unlinks them.
                Successful stop permits reuse before caller cleanup. Retained
                output aliases can delay reuse. Stopping waits for every arena call
                already in progress to complete before it releases the borrowed
                objects; the region never abandons such a call on a deadline.
                Builtin capacity waits use their configured ``acquire_timeout``. A
                custom backend whose ``begin_unit``, ``write_binary`` or
                ``read_binary`` can wait without bound must return or raise once the
                caller calls its ``close``; call ``close`` before stopping a pipeline
                that is blocked on it. Caller cleanup after successful stop belongs
                in a finally block.

            buffer_size: At most this many items are buffered into a single transfer *at
                this marker*. Default ``1`` (one item per transfer).

                Crossing a process boundary costs a fixed amount per transfer — the pickle
                and unpickle calls, the queue feeder-thread handoff and the pipe write —
                regardless of how small the item is. Buffering amortizes that over several
                items. Costs that are inherently *per item* are not amortized: a tensor still
                needs its own shared-memory segment whether or not it shares a transfer.

                Each marker sizes the handoff that happens where it sits, so a region's two
                directions are configured independently::

                    .to(pool, buffer_size=32)      # 32 rows per transfer into the workers
                    .aggregate(batch_size)
                    .to(MAIN_PROCESS, buffer_size=2)   # 2 batches per transfer coming back

                Keeping them separate matters because the two directions rarely carry
                comparable items: with an :py:meth:`aggregate` inside the region, single rows
                go in and whole batches come back, so one number cannot be right for both.

                It is an upper bound, not a fixed grouping: a partial buffer is flushed at the
                end of a stream and at every epoch boundary, so the last transfer of each is
                usually short.

                The buffering is **transparent**: stages on both sides still receive individual
                items, so ``buffer_size`` is independent of any :py:meth:`aggregate` you place
                inside or outside the region.

                The trade-off is latency: up to ``buffer_size - 1`` items are held while a
                transfer fills, so a value well above what the producing side can keep up with
                delays the first results. It also raises the in-flight item bound, since each
                queued transfer now holds up to ``buffer_size`` items.

                .. warning::

                   Whole transfers, not individual items, are distributed across the pool's
                   workers. Keep ``buffer_size × max_workers`` well below the number of items
                   in a stream (or in one epoch, for a
                   :py:meth:`continuous source <add_source>`), or some workers get no work at
                   all: 50 items per epoch with ``max_workers=8`` and ``buffer_size=64`` puts
                   every item in one transfer on a single worker and leaves the other seven
                   idle.

            background_tasks: Factories of :py:class:`~spdl.pipeline.BackgroundTask` objects
                that run inside each worker of the region this call opens. Use it to observe a
                worker from the inside, such as sampling its resource usage::

                    .to(ProcessPoolExecutorConfig(max_workers=4, mp_context="forkserver"),
                        background_tasks=[partial(MyMonitor, interval=10)])

                A region worker runs its stages as a nested pipeline, and these tasks are added
                to that pipeline's background tasks, after the defaults set with
                :py:func:`~spdl.pipeline.config.set_default_background_tasks`. They run on the
                worker's event loop, with the same semantics as the ``background_tasks`` of
                :py:func:`~spdl.pipeline.build_pipeline`: each factory is called when the nested
                pipeline starts, after the executor's ``initializer``; a factory or task that
                raises is logged and does not fail the region; and the tasks are cancelled when
                the nested pipeline completes. A task must not block the event loop: run
                blocking work in an executor.

                Their lifetime is the nested pipeline's. A region with a
                :py:meth:`continuous source <add_source>` builds it once per worker, so the
                tasks run for the worker's lifetime. Otherwise the worker builds a new nested
                pipeline for each input stream it receives, and another to wait for the next
                stream, so the tasks start and stop at every stream boundary. Cancellation
                cleanup is best effort: a worker that does not exit within the pool's grace
                period at shutdown is terminated.

                With the ``"spawn"`` and ``"forkserver"`` start methods, and for subinterpreter
                regions, the factories must be picklable: use a module-level class or function,
                or a :py:func:`functools.partial` of one with picklable arguments. This is
                checked when the pipeline is built. Passing background tasks together with
                :py:data:`~spdl.pipeline.defs.MAIN_PROCESS` is an error, because that call
                opens no region; for the main process, use :py:func:`~spdl.pipeline.build_pipeline`
                or :py:func:`~spdl.pipeline.config.set_default_background_tasks`.

        .. note::

           The region must be closed with ``to(MAIN_PROCESS)`` before :py:meth:`add_sink`, a
           stage inside a region may not use ``output_order="input"`` (order cannot be preserved
           across independent workers), and a subinterpreter region requires Python 3.14+. These
           are checked when the pipeline is built.
        """
        if isinstance(target, Executor):
            raise TypeError(
                "`to()` takes a serializable execution target (ProcessPoolExecutorConfig, "
                "InterpreterPoolExecutorConfig, or MAIN_PROCESS), not a live Executor. To run a single "
                "stage on a custom executor, pass it to `pipe(executor=...)` instead."
            )
        if not isinstance(
            target,
            (ProcessPoolExecutorConfig, InterpreterPoolExecutorConfig, _MainProcess),
        ):
            raise TypeError(
                "`to()` target must be a ProcessPoolExecutorConfig, InterpreterPoolExecutorConfig, or "
                f"MAIN_PROCESS. Got: {type(target).__name__}."
            )
        # Raised here so it points at the offending `to()` call. `get_config()` re-checks the
        # assembled markers, but a `PipelineConfig` hand-built without the builder and passed
        # straight to `build_pipeline()` bypasses both.
        _validate_buffer_size(buffer_size)
        self._process_args.append(
            PlacementConfig(
                target=target,
                buffer_size=buffer_size,
                arena=arena,
                background_tasks=tuple(background_tasks or ()),
            )
        )
        return self

    def path_variants(
        self,
        router: Callable,
        paths: Sequence,
        name: str | None = None,
        batched: bool = False,
    ) -> "PipelineBuilder[T, U]":
        """Route items to different processing paths based on a router function.

        .. versionadded:: 0.6.0
           The ``batched`` argument.

        .. versionchanged:: 0.8.0
           Per-item routing uses bounded lookahead so a full path queue does not
           immediately prevent dispatch to other paths. Order within each path
           is preserved. All pending routes drain at epoch and source boundaries.

        Args:
            router: A callable that selects the path for each input. In per-item
                mode (default) it takes an item and returns an int index. In
                ``batched`` mode it takes a batch (list) and returns one int index
                per element (same length as the batch).
            paths: A sequence of paths, where each path is a sequence of
                pipe configs.
            name: Optional name for the stage.
            batched: If True, route whole batches instead of single items: the
                batch is partitioned into per-path sub-batches (each path op takes
                and returns a list) and merged back into one batch. Aggregate the
                source into batches upstream of this stage. See
                :py:func:`~spdl.pipeline.defs.PathVariants`.
        """
        cfg = PathVariants(router, paths, name=name, batched=batched)  # type: ignore[call-overload]
        self._process_args.append(cfg)
        return self

    def add_sink(
        self,
        buffer_size: int = 3,
    ) -> "PipelineBuilder[T, U]":
        """Attach a buffer to the end of the pipeline.

        Args:
            buffer_size: The size of the buffer. Pass ``0`` for unlimited buffering.
        """
        if self._sink is not None:
            raise ValueError("Sink is already set.")

        self._sink = SinkConfig(buffer_size)
        return self

    def get_config(self) -> PipelineConfig[U]:
        """Get the pipeline configuration.

        Returns:
            A PipelineConfig object representing the current pipeline configuration.

        Raises:
            RuntimeError: If source or sink is not set, or a subinterpreter region is used on
                Python < 3.14.
            ValueError: If an execution region opened by :py:meth:`to` is not closed with
                ``to(MAIN_PROCESS)`` before the sink, or a stage inside a region uses
                ``output_order="input"``.
        """
        if (src := self._src) is None:
            raise RuntimeError("Source is not set. Did you call `add_source`?")

        if (sink := self._sink) is None:
            raise RuntimeError("Sink is not set. Did you call `add_sink`?")

        _validate_executor_regions(self._process_args)

        return PipelineConfig(src, self._process_args, sink)

    def build(
        self,
        *,
        num_threads: int,
        max_failures: int | Fraction = -1,
        report_stats_interval: float = -1,
        queue_class: _QueueFactory | None = None,
        task_hook_factory: Callable[[StageInfo], list[TaskHook]] | None = None,
        stage_id: int = 0,
        use_thread_output_queue: bool | type[ThreadOutputQueue] | None = None,
    ) -> Pipeline[U]:
        """Build the pipeline.

        Args:
            num_threads: The number of threads in the thread pool attached to
                async event loop.

            max_failures: The maximum number (int) or rate (Fraction) of failures each pipe
                stage can have before the pipeline is halted.
                When an int is provided, it specifies the maximum count of failures.
                Setting ``-1`` (default) disables it.
                When a Fraction is provided (e.g., Fraction(1, 10) for 10%), it specifies
                the maximum failure rate (failures / invocations).

                .. versionchanged:: 0.8.0

                   A zero limit also applies to stages inside ``.to()`` worker regions.

            report_stats_interval: When provided, report the pipeline performance stats
                every given interval. Unit: [sec]

                This is only effective if there is no custom hook or custom AsyncQueue
                provided for stages. The argument is passed to
                :py:class:`TaskStatsHook` and :py:class:`StatsQueue`.

                If a custom stage hook is provided and stats report is needed,
                you can instantiate :py:class:`TaskStatsHook` and include
                it in the hooks provided to :py:meth:`PipelineBuilder.pipe`.

                Similarly if you are providing a custom :py:class:`AsyncQueue` class,
                you need to implement the same logic by your self.

            queue_class: If provided, override the queue class used to connect stages.
                Must be a class (not an instance) inherits :py:class:`AsyncQueue`.

            task_hook_factory: If provided, used to create task hook objects, given a
                name of the stage. If ``None``, a default hook,
                :py:class:`TaskStatsHook` is used.
                To disable hooks, provide a function that returns an empty list.

            stage_id: The index of the initial stage  used for logging.

            use_thread_output_queue: ``None`` (the default) uses
                :py:class:`~spdl.pipeline.config.ThreadOutputQueueConfig`, set by
                :py:func:`~spdl.pipeline.config.set_default_thread_output_queue_config`.
                Its initial configuration selects the stats-enabled thread sink.
                Explicit ``False`` keeps the async sink; ``True`` selects the configured
                thread class. A :py:class:`~spdl.pipeline.ThreadOutputQueue`
                subclass selects that class explicitly. Use
                :py:class:`~spdl.pipeline.StatsThreadOutputQueue` for background
                statistics and custom reporting callbacks. See these class
                docstrings for usage and subclassing examples. ``queue_class``
                continues to configure internal stage queues independently.

                .. versionchanged:: 0.9.0
                   A thread-output queue class can be supplied explicitly.
                   ``None`` resolves the explicit default configuration, which now
                   enables the stats-enabled thread sink by default.

        .. seealso::

           :py:meth:`~spdl.pipeline.PipelineBuilder.to`
              Run a region of stages in a subprocess (or subinterpreter) worker pool.
        """
        return build_pipeline(
            self.get_config(),
            num_threads=num_threads,
            max_failures=max_failures,
            queue_class=queue_class,
            report_stats_interval=report_stats_interval,
            task_hook_factory=task_hook_factory,
            stage_id=stage_id,
            use_thread_output_queue=use_thread_output_queue,
        )
