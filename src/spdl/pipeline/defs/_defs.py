# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import abc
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
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from functools import partial
from importlib import import_module
from typing import (
    Any,
    Generic,
    Literal,
    overload,
    Protocol,
    runtime_checkable,
    TYPE_CHECKING,
    TypeAlias,
    TypeVar,
)

from spdl.pipeline._arena import _is_arena_backend
from spdl.pipeline._common._convert import (
    _is_asyncgen_callable,
    _is_callable,
)
from spdl.pipeline._common._source_locator import locate_source
from spdl.pipeline._common._types import _TCallables, _TMergeOp

T = TypeVar("T")
U = TypeVar("U")
_T_contra = TypeVar("_T_contra", contravariant=True)
_U_co = TypeVar("_U_co", covariant=True)

# TODO: Revisit this split after the checker moves to Python 3.14;
# keep Python 3.11/3.12 runtime compatibility when merging the declarations.
if TYPE_CHECKING:
    _ConfigOutput = TypeVar("_ConfigOutput", default=Any)
else:
    _ConfigOutput = TypeVar("_ConfigOutput")

__all__ = [
    "_PipeArgs",
    "_PipeType",
    "_TPipeInputs",
    "_TStage",
    "MergeConfig",
    "PipeConfig",
    "AggregateConfig",
    "Collate",
    "DisaggregateConfig",
    "_SubprocessPipelineConfig",
    "_MainProcess",
    "ExecutorConfig",
    "ProcessPoolExecutorConfig",
    "InterpreterPoolExecutorConfig",
    "MAIN_PROCESS",
    "PlacementConfig",
    "PipelineConfig",
    "SinkConfig",
    "SourceConfig",
    "Merge",
    "Pipe",
    "Aggregate",
    "Aggregator",
    "Disaggregate",
    "PathVariants",
    "PathVariantsConfig",
]


################################################################################
# Source
################################################################################
@dataclass(frozen=True)
class SourceConfig(Generic[T]):
    """A source configuration.

    A source in Pipeline yields a series of input data, that is going to be
    processed by downstream pipes.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    source: Iterable[T] | AsyncIterable[T]
    """Generates the series of source data. See
    :py:meth:`~spdl.pipeline.PipelineBuilder.add_source` for source ownership and
    iterator cleanup timing."""

    continuous: bool = False
    """If True, the source continuously re-iterates, injecting a sentinel
    object representing an epoch boundary between iterations. This enables
    multi-epoch pipeline reuse without rebuilding."""

    def __post_init__(self) -> None:
        if not (hasattr(self.source, "__aiter__") or hasattr(self.source, "__iter__")):
            raise ValueError("Source must be either generator or async generator.")

    def __repr__(self) -> str:
        # Overwrite source repr because it might print a huge string.
        source_class = self.source.__class__.__name__
        try:
            loc = locate_source(self.source)
            if loc.file_path and loc.line_number:
                source_info = f"<{source_class} at {loc.file_path}:{loc.line_number}>"
            else:
                source_info = f"<{source_class} object at 0x{id(self.source):0x}>"
        except Exception:
            source_info = f"<{source_class} object at 0x{id(self.source):0x}>"
        return f"SourceConfig(source={source_info})"


##############################################################################
# Merge mechanism
##############################################################################


@dataclass(frozen=True)
class MergeConfig:
    """MergeConfig()

    Merge multiple pipelines into one output queue.
    Use :py:func:`Merge` to create a config.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    pipeline_configs: "tuple[PipelineConfig[Any], ...]"
    """The pipeline configurations to merge."""

    op: _TMergeOp | None = None
    """Optional custom merge operation.

    If provided, this custom operation will be used to merge items from the input queues.
    The operation should be an async function with signature:
    ``(name: str, input_queues: Sequence[Queue], output_queue: Queue) -> None``

    If not provided, the default merge operation will be used, which passes items from
    all input queues to the output queue in the order they become available.
    """

    def __post_init__(self) -> None:
        if len(self.pipeline_configs) < 1:
            raise ValueError(
                "MergeConfig must have at least one upstream pipeline configs."
            )

    def __repr__(self) -> str:
        lines = ["MergeConfig("]

        # Add op info if present
        if self.op is not None:
            try:
                loc = locate_source(self.op)
                op_info = (
                    f"{loc.name} at {loc.file_path}:{loc.line_number}"
                    if loc.file_path and loc.line_number
                    else loc.name
                )
            except Exception:
                op_info = getattr(self.op, "__name__", repr(self.op))
            lines.append(f"  op={op_info}")

        # Add each pipeline config with proper indentation
        for i, pipeline_cfg in enumerate(self.pipeline_configs, 1):
            lines.append(f"  Pipeline {i}:")
            # Get pipeline repr and indent each line
            pipeline_repr = repr(pipeline_cfg)
            for line in pipeline_repr.split("\n"):
                lines.append(f"    {line}")

        lines.append(")")
        return "\n".join(lines)


################################################################################
# Pipe
################################################################################
class _PipeType(IntEnum):
    Pipe = 1
    OrderedPipe = 2
    Aggregate = 3
    Disaggregate = 4


@dataclass
class _PipeArgs(Generic[T, U]):
    op: _TCallables[T, U]
    executor: Executor | None = None
    concurrency: int = 1

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError(
                f"`concurrency` value must be >= 1. Found: {self.concurrency}"
            )


@dataclass(frozen=True)
class PipeConfig(Generic[T, U]):
    """PipeConfig()

    A pipe configuration.

    The pipe is an operation applied to an incoming data.

    Use factory functions :py:func:`Pipe`, :py:func:`Aggregate`
    or :py:func:`Disaggregate` to create a config.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    name: str
    """Name of the pipe."""

    _type: _PipeType

    _args: _PipeArgs[T, U]

    _max_failures: int | Fraction | None = None

    def __post_init__(self) -> None:
        op = self._args.op
        if _is_asyncgen_callable(op):
            if self._type == _PipeType.OrderedPipe:
                raise ValueError(
                    "pipe does not support async generator function "
                    "when `output_order` is 'input'."
                )

    def __repr__(self) -> str:
        match self._type:
            case _PipeType.Pipe | _PipeType.OrderedPipe:
                args = [
                    f"concurrency={self._args.concurrency}",
                ]
                if self._args.executor is not None:
                    args.append(f"executor={self._args.executor!r}")
                if self._type == _PipeType.OrderedPipe:
                    args.append("output_order='input'")

                # Add source location for the op
                try:
                    loc = locate_source(self._args.op)
                    if loc.file_path and loc.line_number:
                        args.append(
                            f"op={loc.name} at {loc.file_path}:{loc.line_number}"
                        )
                except Exception:
                    pass

                return f"{self.name}({', '.join(args)})"
            case _PipeType.Aggregate | _PipeType.Disaggregate:
                return self.name
            case _:
                return str(self._type)


class Aggregator(abc.ABC):
    """Abstract base class for custom aggregation operations.

    When you pass an :py:class:`Aggregator` instance to
    :py:func:`Aggregate`, the pipeline will:

    1. Call :py:meth:`accumulate` for each incoming item
    2. Call :py:meth:`flush` when the stream ends (if ``drop_last=False``)

    The ``drop_last`` parameter controls whether :py:meth:`flush` is called:

    - ``drop_last=False`` (default): :py:meth:`flush` is called at EOF,
      allowing you to emit any remaining buffered items
    - ``drop_last=True``: :py:meth:`flush` is NOT called at EOF,
      effectively dropping incomplete batches

    Example:
        .. code-block:: python

            from spdl.pipeline import PipelineBuilder
            from spdl.pipeline.defs import Aggregator

            class SizeBasedAggregator(Aggregator):
                '''Aggregate strings when total size exceeds threshold.'''
                def __init__(self, threshold: int = 10):
                    self.threshold = threshold
                    self.buffer: list[str] = []
                    self.size = 0

                def accumulate(self, item: str) -> str | None:
                    '''Add item to buffer and emit when threshold reached.'''
                    self.buffer.append(item)
                    self.size += len(item)

                    if self.size >= self.threshold:
                        result = "".join(self.buffer)
                        self.buffer = []
                        self.size = 0
                        return result
                    return None  # Skip until threshold reached

                def flush(self) -> str | None:
                    '''Emit remaining buffer when stream ends.'''
                    if self.buffer:
                        result = "".join(self.buffer)
                        self.buffer = []
                        self.size = 0
                        return result
                    return None  # Nothing to emit

            # Use with drop_last=False (default) to emit remaining items
            pipeline = (
                PipelineBuilder()
                .add_source(["a", "bb", "ccc", "dddd", "e", "ff"])
                .aggregate(SizeBasedAggregator(threshold=10))
                .build()
            )

            # Use with drop_last=True to drop incomplete batches
            pipeline = (
                PipelineBuilder()
                .add_source(["a", "bb", "ccc", "dddd", "e", "ff"])
                .aggregate(SizeBasedAggregator(threshold=10), drop_last=True)
                .build()
            )

    .. seealso::

       :py:func:`Aggregate`
          Function to create aggregation configurations.

       :py:class:`Collate`
          The aggregator used when calling :py:func:`Aggregate` or
          :py:meth:`spdl.pipeline.PipelineBuilder.aggregate` with an integer.
    """

    @abc.abstractmethod
    def accumulate(self, item: Any) -> Any | None:
        """Process an incoming item and optionally emit an aggregated result.

        This method is called for each item in the stream. It should add the item
        to an internal buffer and return an aggregated result when ready, or return
        ``None`` to skip emission and continue buffering.

        Args:
            item: An item from the input stream to process.

        Returns:
            The aggregated result to emit, or ``None`` to skip emission.
        """
        ...

    @abc.abstractmethod
    def flush(self) -> Any | None:
        """Emit any remaining buffered items when the stream ends.

        This method is called when the stream ends (EOF reached) and
        ``drop_last=False``. It should emit any remaining buffered items that
        haven't been emitted yet by :py:meth:`accumulate`.

        Returns:
            The final aggregated result from remaining items, or ``None`` if
            there's nothing to emit.

        Note:
            This method is ONLY called when ``drop_last=False``. When
            ``drop_last=True``, this method is NOT called, and any remaining
            buffered items are effectively dropped.
        """
        ...


@dataclass(frozen=True)
class AggregateConfig(Generic[T]):
    """Configuration for aggregation operation.

    .. versionchanged:: 0.2.1

       The config has been generalized to support custom aggregation method.
       You can provide a custom implementation by subclassing
       :py:class:`Aggregator` class and passing it via ``op``.

       With this change, ``num_items`` has been moved to :py:class:`Collate`.

       - **Before** ``AggregateConfig(..., num_items=N, ...)``
       - **After** ``AggregateConfig(..., op=Collate(N), ...)``

    .. note::

       You can use :py:func:`Aggregate` to instantiate this config.
    """

    name: str
    """Name of the aggregation stage."""

    op: Aggregator
    """Aggregation operation. It must be a subclass of :py:class:`Aggregator`"""

    drop_last: bool = False
    """Whether to drop the last aggregation."""

    _type: _PipeType = _PipeType.Aggregate

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class DisaggregateConfig(Generic[T]):
    """Configuration for disaggregation operation.

    Slices incoming lists of items and yields them one by one.
    """

    name: str
    """Name of the disaggregation stage."""

    _type: _PipeType = _PipeType.Disaggregate

    def __repr__(self) -> str:
        return self.name or "disaggregate"


@dataclass(frozen=True)
class _SubprocessPipelineConfig:
    """Internal config for a fused region of pipe stages run in a worker pool.

    Not user-facing. Produced by the fusion pass (``_fuse_marked_regions``), which replaces a
    ``.to()`` region — the span of stages between two
    :py:class:`~spdl.pipeline.defs.PlacementConfig` markers — with a single stage that executes
    the span as one nested pipeline inside a subprocess (or subinterpreter) worker pool,
    eliminating the inter-stage IPC of round-tripping data back to the main process.
    """

    name: str
    """Name of the fused stage."""

    handle: Any
    """The picklable submit-side handle (``_SubprocessPipelineHandle``) for the worker pool."""


################################################################################
# Executor placement (region markers for `.to()`)
################################################################################


@dataclass(frozen=True)
class ExecutorConfig:
    """**[Experimental]** Base spec for a worker-pool executor.

    A serializable description of a pool of workers, materialized into a live executor by
    the pipeline. Subclassed by :py:class:`ProcessPoolExecutorConfig` and
    :py:class:`InterpreterPoolExecutorConfig`; those subclasses are used as ``.to()``
    placement targets (via :py:class:`PlacementConfig`).

    .. versionadded:: 0.6.0
    """

    max_workers: int | None = None
    """Number of workers. If ``None``, defaults to the number of CPUs."""

    initializer: Callable[..., object] | None = None
    """Callable run once in each worker before it processes any work."""

    initargs: tuple[Any, ...] = ()
    """Positional arguments passed to ``initializer``."""

    def _build(
        self,
        stages: "Sequence[_TStage]",
        backend: Any,
        report_stats_interval: float,
        fail_fast: bool,
        continuous: bool,
        input_buffer_size: int,
        output_buffer_size: int,
    ) -> tuple[_SubprocessPipelineConfig, Any]:
        """Internal hook for building a fused worker region for this executor.

        Override this method in a subclass to customize region construction.
        The base implementation raises ``NotImplementedError``. Process and
        interpreter pool configurations implement their own builders; subclasses
        can call ``super()._build(...)`` to reuse those implementations.

        Args:
            stages (Sequence): Stage configs inside the worker region.
            backend (Any): Worker backend selected for the placement.
            report_stats_interval (float): Worker statistics reporting interval.
            fail_fast (bool): Whether to stop on the first worker failure.
            continuous (bool): Whether workers persist across source epochs.
            input_buffer_size (int): Items transferred into the region at once.
            output_buffer_size (int): Items transferred out of the region at once.

        Returns:
            tuple: Replacement stage config and its worker pool. The pipeline
            owns the pool and calls its ``shutdown()`` method during cleanup.

        Raises:
            NotImplementedError: The configuration has no pool implementation.

        .. versionadded:: 0.8.0

        Example:
            Append ``transform`` to each worker region::

                class CustomExecutorConfig(ProcessPoolExecutorConfig):
                    def _build(self, stages, *args, **kwargs):
                        stages = [*stages, Pipe(transform)]
                        return super()._build(stages, *args, **kwargs)
        """
        raise NotImplementedError(f"Unsupported executor config: {type(self).__name__}")


@dataclass(frozen=True)
class ProcessPoolExecutorConfig(ExecutorConfig):
    """**[Experimental]** A worker-pool executor backed by subprocesses.

    Used as a ``.to()`` target to run a region's stages in a pool of worker *processes*
    as one nested pipeline — the op->op handoff stays in the worker, so intermediate
    values are not copied back to the main process and need not be picklable. The region
    ends at the next ``.to()`` target (see :py:data:`MAIN_PROCESS`).

    .. versionadded:: 0.6.0
    """

    mp_context: str | None = None
    """Multiprocessing start method (e.g. ``"spawn"``, ``"fork"``, ``"forkserver"``),
    as accepted by :py:func:`multiprocessing.get_context`. ``None`` uses the default
    context."""

    def _build(
        self,
        stages: "Sequence[_TStage]",
        backend: Any,
        report_stats_interval: float,
        fail_fast: bool,
        continuous: bool,
        input_buffer_size: int,
        output_buffer_size: int,
    ) -> tuple[_SubprocessPipelineConfig, Any]:
        return import_module("spdl.pipeline._fuse")._build_fused_stage_core(
            stages,
            spec=self,
            backend=backend,
            report_stats_interval=report_stats_interval,
            fail_fast=fail_fast,
            continuous=continuous,
            input_buffer_size=input_buffer_size,
            output_buffer_size=output_buffer_size,
        )


@dataclass(frozen=True)
class InterpreterPoolExecutorConfig(ExecutorConfig):
    """**[Experimental]** A worker-pool executor backed by subinterpreters.

    Like :py:class:`ProcessPoolExecutorConfig`, but the workers are Python
    *subinterpreters* (:py:mod:`concurrent.interpreters`) sharing the process rather than
    separate processes. There is no ``mp_context`` because no new process is started.

    .. note::

       Requires Python 3.14 or later; using this target on an older interpreter is an
       error. NumPy and PyTorch cannot be imported inside a subinterpreter, so a region
       whose stages need them must use :py:class:`ProcessPoolExecutorConfig` instead.

    .. versionadded:: 0.6.0
    """

    def _build(
        self,
        stages: "Sequence[_TStage]",
        backend: Any,
        report_stats_interval: float,
        fail_fast: bool,
        continuous: bool,
        input_buffer_size: int,
        output_buffer_size: int,
    ) -> tuple[_SubprocessPipelineConfig, Any]:
        return import_module("spdl.pipeline._fuse")._build_fused_stage_core(
            stages,
            spec=self,
            backend=backend,
            report_stats_interval=report_stats_interval,
            fail_fast=fail_fast,
            continuous=continuous,
            input_buffer_size=input_buffer_size,
            output_buffer_size=output_buffer_size,
        )


@dataclass(frozen=True)
class _MainProcess:
    """Sentinel ``.to()`` target for the main process. Use the :py:data:`MAIN_PROCESS`
    singleton rather than instantiating this type."""

    def __repr__(self) -> str:
        return "MAIN_PROCESS"


MAIN_PROCESS: _MainProcess = _MainProcess()
"""**[Experimental]** The main-process execution target. Pass to
:py:meth:`spdl.pipeline.PipelineBuilder.to`
to close a worker-pool region and bring subsequent stages back to the main process.

.. versionadded:: 0.6.0
"""


@dataclass(frozen=True)
class PlacementConfig:
    """**[Experimental]** A region marker designating where the subsequent stages execute.

    Sits among the stage configs in :py:attr:`PipelineConfig.pipes`: every stage after
    this marker (until the next :py:class:`PlacementConfig`) runs on :py:attr:`target`.
    :py:meth:`spdl.pipeline.PipelineBuilder.to` appends one of these. A pipeline
    implicitly starts on the main process, so a marker is needed only to enter a
    worker-pool region and (with :py:data:`MAIN_PROCESS`) to leave it.

    .. versionadded:: 0.6.0
    """

    target: "ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig | _MainProcess"
    """Where the stages following this marker execute."""

    name: str = "placement"
    """Name of the marker (used only for display)."""

    buffer_size: int = 1
    """At most this many items are buffered into one transfer *at this marker*.

    Crossing a process boundary costs a fixed amount per transfer — the pickle and unpickle
    calls, the queue feeder-thread handoff and the pipe write — no matter how small the item is.
    ``1`` (the default) passes one item at a time; a larger value amortizes that over several
    items. Per-item costs are unaffected: a tensor still needs its own shared-memory segment
    whether or not it shares a transfer.

    Each marker sizes the handoff that happens where it sits, so a region's entry and exit are
    configured independently: the marker that *opens* a region sizes data flowing into its
    workers, and the marker that *closes* it sizes results flowing back. That separation
    matters because the two directions rarely carry comparable items — a region ending in
    :py:func:`Aggregate` takes single rows in and returns whole batches.

    It is an upper bound rather than a fixed grouping: a partial buffer is flushed at the end of
    a stream and at every epoch boundary, so the last transfer is usually short.

    The buffering is transparent — stages on both sides still see individual items, so this is
    independent of any :py:func:`Aggregate` inside or outside the region.

    .. versionadded:: 0.7.0
    """

    arena: object | None = None
    """Borrow a caller-owned arena object or one independent object per worker.

    A sequence is snapshotted to an immutable tuple. Custom storage endpoints
    conform to ``ArenaProtocol`` structurally; callers provide concrete arena
    objects, not protocol inheritance or payload lifetime anchors. One object
    requires one worker; a pool with N workers requires N independent objects.
    A single SPSC allocation must not serve two directions or concurrently
    active regions.

    The pipeline never closes or unlinks these objects. After successful stop,
    callers may reuse them, then close/unlink in their own finally block. Early
    cancellation may invalidate an arena. Stopping waits for every arena call
    already in progress to complete; the region never abandons such a call on a
    deadline. Builtin capacity waits use their configured ``acquire_timeout``. A
    custom backend that can wait without bound must return or raise once the
    caller calls its ``close``, which the caller does before stopping a pipeline
    blocked on it.

    .. versionadded:: 0.9.0
    """

    background_tasks: Sequence[Callable[[], Any]] = ()
    """Factories of :py:class:`~spdl.pipeline.BackgroundTask` objects run in each worker of
    the region this marker opens.

    They are added to the background tasks of the nested pipeline that runs the region's stages
    in each worker, so they run on the worker's event loop for as long as that pipeline runs:
    the worker's lifetime with a continuous source; otherwise they restart at every input
    stream boundary. Errors are
    logged and do not fail the region. Only a marker that opens a worker-pool region accepts
    them. The sequence is snapshotted to a tuple. With the ``"spawn"`` and ``"forkserver"``
    start methods, and for subinterpreter regions, the factories must be picklable.

    .. versionadded:: 0.9.0
    """

    def __post_init__(self) -> None:
        self._validate_background_tasks()
        if self.arena is None:
            return
        if isinstance(self.target, InterpreterPoolExecutorConfig):
            raise ValueError("Arena transport requires a process region")
        if _is_arena_backend(self.arena):
            return
        if not isinstance(self.arena, Sequence) or isinstance(
            self.arena, (str, bytes, bytearray)
        ):
            raise TypeError("arena must be a transport object or a sequence of objects")
        objects = tuple(self.arena)
        if not all(_is_arena_backend(obj) for obj in objects):
            raise TypeError("Each object must be an arena backend")
        object.__setattr__(self, "arena", objects)

    def _validate_background_tasks(self) -> None:
        tasks = self.background_tasks
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
            raise TypeError(
                "background_tasks must be a sequence of background task factories. "
                f"Got: {type(tasks).__name__}."
            )
        tasks = tuple(tasks)
        for factory in tasks:
            if not callable(factory):
                raise TypeError(
                    "Each background task must be a callable that returns a "
                    f"BackgroundTask. Got: {factory!r}."
                )
        if tasks and isinstance(self.target, _MainProcess):
            raise ValueError(
                "background_tasks run in the workers of the region a marker opens, and "
                "MAIN_PROCESS opens no region. For main-process background tasks, use "
                "`build_pipeline(background_tasks=...)` or `set_default_background_tasks`."
            )
        object.__setattr__(self, "background_tasks", tasks)

    def __repr__(self) -> str:
        buf = f", buffer_size={self.buffer_size}" if self.buffer_size != 1 else ""
        arena = f", arena={self.arena!r}" if self.arena is not None else ""
        bg = (
            f", background_tasks={list(self.background_tasks)!r}"
            if self.background_tasks
            else ""
        )
        return f"{self.name}({self.target!r}{buf}{arena}{bg})"


################################################################################
# PathVariants
################################################################################

# path_variants routers. Per-item mode maps one item to one path index; ``batched``
# mode maps a batch (Sequence) to one index per element. Either form may be sync or
# async. The two are kept as distinct aliases so ``PathVariants`` can ``@overload`` on
# ``batched`` and give each mode its own router signature; ``_TRouter`` is their union,
# used where a value may be either (the config field, the internal router coroutine).
_TItemRouter: TypeAlias = Callable[[Any], int] | Callable[[Any], Awaitable[int]]
_TBatchRouter: TypeAlias = (
    Callable[[Sequence[Any]], Sequence[int]]
    | Callable[[Sequence[Any]], Awaitable[Sequence[int]]]
)
_TRouter: TypeAlias = _TItemRouter | _TBatchRouter


@dataclass(frozen=True)
class PathVariantsConfig(Generic[T]):
    """Configuration for variant path routing.

    Use :py:func:`PathVariants` to create a config.

    Routes each incoming item to one of several processing paths based on a
    router function. All paths produce the same output type and their outputs
    are merged back into a single stream.

    This is useful when items need different processing depending on runtime
    conditions. For example:

    - **Caching**: route cached items to a fast cache-read path while
      uncached items go through full data loading.
    - **Hybrid processing**: split items between local and remote processing
      based on size or availability.

    .. raw::

       prev_node → router → path0_first → ... → path0_end ─┐
                          → path1_first → ... → path1_end ─┤→ merge → downstream
                          → pathN_first → ... → pathN_end ─┘

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.

    Example:

    .. code-block:: python

       from spdl.pipeline import PipelineBuilder

       def cache_router(item):
           return 0 if item in cache else 1

       pipeline = (
           PipelineBuilder()
           .add_source(items)
           .path_variants(
               router=cache_router,
               paths=[
                   [Pipe(load_from_cache)],   # path 0: cache hit
                   [Pipe(load_from_source)],  # path 1: cache miss
               ],
           )
           .add_sink(buffer_size=10)
           .build()
       )

    .. note::

       Paths can only contain pipe stages (:py:class:`PipeConfig`,
       :py:class:`AggregateConfig`, :py:class:`DisaggregateConfig`, or
       nested :py:class:`PathVariantsConfig`). :py:class:`SourceConfig`
       and :py:class:`SinkConfig` are not allowed in paths.
    """

    name: str
    """Name of the path variants stage."""

    router: _TRouter
    """A function that selects the path for each input.

    In per-item mode (default) it takes an item and returns an int index. In
    ``batched`` mode it takes a batch (list) and returns one int index per
    element. Either form can be a regular function or an async function/callable."""

    paths: tuple[
        tuple[
            # pyrefly: ignore [not-a-type]
            "PipeConfig[Any, Any]"
            " | AggregateConfig[Any]"
            " | DisaggregateConfig[Any]"
            " | PathVariantsConfig[Any]",
            ...,
        ],
        ...,
    ]
    """Alternative processing paths. Each path is a tuple of pipe configs."""

    batched: bool = False
    """If True, route whole batches instead of single items.

    Each incoming item is a batch (a list). ``router(batch)`` returns one path
    index per element; the batch is partitioned into per-path sub-batches (lists,
    order preserved), each path processes its sub-batch as a list, and the merge
    concatenates the sub-batches back into one batch. This amortizes the routing
    and fan-out/fan-in overhead over a whole batch instead of paying it per item.
    Aggregate the source into batches upstream of this stage when using it."""

    def __post_init__(self) -> None:
        if not _is_callable(self.router):
            raise ValueError("router must be callable.")
        if len(self.paths) < 1:
            raise ValueError("PathVariantsConfig must have at least 1 path.")
        for i, path in enumerate(self.paths):
            if len(path) == 0:
                raise ValueError(
                    f"Path {i} is empty. Each path must have at least one config."
                )
            for j, cfg in enumerate(path):
                if isinstance(cfg, SourceConfig):
                    raise ValueError(
                        f"Path {i}, position {j}: SourceConfig is not allowed "
                        f"inside PathVariants paths."
                    )
                if isinstance(cfg, SinkConfig):
                    raise ValueError(
                        f"Path {i}, position {j}: SinkConfig is not allowed "
                        f"inside PathVariants paths."
                    )

    def __repr__(self) -> str:
        path_strs = []
        for i, path in enumerate(self.paths):
            configs = ", ".join(repr(c) for c in path)
            path_strs.append(f"path{i}=[{configs}]")
        return f"PathVariants({', '.join(path_strs)})"


################################################################################
# Sink
################################################################################
@dataclass(frozen=True)
class SinkConfig(Generic[_ConfigOutput]):
    """A sink configuration.

    The sink is where the final result of pipeline is buffered.
    Its item type is supplied explicitly; capacity alone does not determine it.
    Unparameterized sink configurations retain dynamic item types.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    buffer_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.buffer_size, int):
            raise ValueError(
                f"`buffer_size` must be int. Found: {type(self.buffer_size)}."
            )
        if self.buffer_size < 1:
            raise ValueError(
                f"`buffer_size` must be greater than 0. Found: {self.buffer_size}"
            )


##############################################################################
# Top-level Config
##############################################################################
_TStage: TypeAlias = (
    PipeConfig[Any, Any]
    | AggregateConfig[Any]
    | DisaggregateConfig[Any]
    | PathVariantsConfig[Any]
    | _SubprocessPipelineConfig
    | PlacementConfig
)


@dataclass(frozen=True)
class PipelineConfig(Generic[_ConfigOutput]):
    """A pipeline configuration.

    A pipeline consists of source, a series of pipes and sink.
    The heterogeneous stage list does not infer the final output type.
    Unparameterized configurations retain dynamic output types; parameterize
    or annotate the configuration when an explicit output type is needed.

    You can use :py:func:`spdl.pipeline.build_pipeline` to build a
    :py:class:`spdl.pipeline.Pipeline` object.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    src: SourceConfig[Any] | MergeConfig
    """Source configuration."""

    pipes: Sequence[_TStage]
    """Pipe configurations."""

    sink: SinkConfig[_ConfigOutput]
    """Sink configuration."""

    def __repr__(self) -> str:
        args = ["PipelineConfig"]

        # Handle source (could be SourceConfig or MergeConfig)
        if isinstance(self.src, MergeConfig):
            # For MergeConfig, add each line with proper indentation
            args.append(" - Source:")
            src_repr = repr(self.src)
            for line in src_repr.split("\n"):
                args.append(f"   {line}")
        else:
            args.append(f" - Source: {self.src!r}")

        # Add pipes
        if self.pipes:
            args.append(" - Pipes:")
        for p in self.pipes:
            args.append(f"   - {p!r}")

        args.append(f" - Sink: {self.sink!r}")
        return "\n".join(args)


##############################################################################
# Specialization for ease of use for users.
##############################################################################
def Merge(
    pipeline_configs: Sequence[PipelineConfig[Any]], op: _TMergeOp | None = None
) -> MergeConfig:
    """Create a :py:class:`MergeConfig`.

    Merge multiple pipelines into one output queue.

    Args:
        pipeline_configs: A list of pipeline configs.
        op: Optional custom merge operation. If provided, this custom operation will be
            used to merge items from the input queues. The operation should be an async
            function with signature:
            ``(name: str, input_queues: Sequence[Queue], output_queue: Queue) -> None``

            If not provided, the default merge operation will be used, which passes items
            from all input queues to the output queue in the order they become available.

            .. versionchanged:: 0.1.7
               Custom merge operations can now exit early without hanging the pipeline.
               The upstream stages are automatically cleaned up when the merge operation
               returns.

    Returns:
        The config object.

    .. admonition:: Example
       :class: note

       Custom round-robin merge operation that checks queues one by one.

       .. code-block::

          import asyncio
          from collections.abc import Sequence

          from spdl.pipeline import (
              build_pipeline,
              is_eof,
              PipelineConfig,
              Merge,
              SourceConfig,
              SinkConfig,
          )

          async def round_robin_merge(
              name: str,
              input_queues: Sequence[asyncio.Queue],
              output_queue: asyncio.Queue,
          ) -> None:
              '''Merge that polls queues in round-robin order.'''
              active_queues = list(input_queues)

              while active_queues:
                  for queue in list(active_queues):
                      item = await queue.get()

                      if is_eof(item):
                          active_queues.remove(queue)
                      else:
                          await output_queue.put(item)

          # Use the custom merge operation
          plc1 = PipelineConfig(
              src=SourceConfig([1, 2, 3]), pipes=[], sink=SinkConfig(10))
          plc2 = PipelineConfig(
              src=SourceConfig([4, 5, 6]), pipes=[], sink=SinkConfig(10))

          pipeline_config = PipelineConfig(
              src=Merge([plc1, plc2], op=round_robin_merge),
              pipes=[],
              sink=SinkConfig(10),
          )

          pipeline = build_pipeline(pipeline_config)

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """
    # pyrefly: ignore [bad-argument-type]
    return MergeConfig(tuple(pipeline_configs), op=op)


def _get_op_name(op: Callable) -> str:
    if isinstance(op, partial):
        return _get_op_name(op.func)
    return getattr(op, "__name__", op.__class__.__name__)


@runtime_checkable
class SupportsGetItem(Protocol[_T_contra, _U_co]):
    """Protocol for classes with ``__getitem__`` method, such as ``dict`` and ``list``."""

    def __getitem__(self, key: _T_contra, /) -> _U_co: ...


_TPipeInputs: TypeAlias = _TCallables[T, U] | SupportsGetItem[T, U]


@overload
def Pipe(
    op: Callable[[T], AsyncIterator[U]],
    /,
    *,
    concurrency: int = ...,
    executor: Executor | None = ...,
    name: str | None = ...,
    output_order: str = ...,
    max_failures: int | Fraction | None = ...,
) -> PipeConfig[T, U]: ...


@overload
def Pipe(
    op: Callable[[T], Awaitable[U]],
    /,
    *,
    concurrency: int = ...,
    executor: Executor | None = ...,
    name: str | None = ...,
    output_order: str = ...,
    max_failures: int | Fraction | None = ...,
) -> PipeConfig[T, U]: ...


@overload
def Pipe(
    op: Callable[[T], Iterator[U]],
    /,
    *,
    concurrency: int = ...,
    executor: Executor | None = ...,
    name: str | None = ...,
    output_order: str = ...,
    max_failures: int | Fraction | None = ...,
) -> PipeConfig[T, U]: ...


@overload
def Pipe(
    op: Callable[[T], U] | SupportsGetItem[T, U],
    /,
    *,
    concurrency: int = ...,
    executor: Executor | None = ...,
    name: str | None = ...,
    output_order: str = ...,
    max_failures: int | Fraction | None = ...,
) -> PipeConfig[T, U]: ...


@overload
def Pipe(
    op: _TPipeInputs[T, U],
    /,
    *,
    concurrency: int = ...,
    executor: Executor | None = ...,
    name: str | None = ...,
    output_order: str = ...,
    max_failures: int | Fraction | None = ...,
) -> PipeConfig[T, U]: ...


def Pipe(
    op: _TPipeInputs[T, U],
    /,
    *,
    concurrency: int = 1,
    executor: Executor | None = None,
    name: str | None = None,
    output_order: str = "completion",
    max_failures: int | Fraction | None = None,
) -> PipeConfig[T, U]:
    """Create a :py:class:`PipeConfig`.

    A pipe applys a function or mapping to the inocming item.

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

            If ``op`` is async, the op still runs as a coroutine on the event loop, and the
            executor becomes the stage's executor: the op runs its synchronous work there by
            calling :py:func:`~spdl.pipeline.run_in_stage_executor`. The executor is visible
            only to the tasks of this stage. ``concurrency`` keeps its meaning, the number of
            items in flight in the stage, while the executor's ``max_workers`` bounds how many
            of their synchronous calls run at once. Without an executor,
            :py:func:`~spdl.pipeline.run_in_stage_executor` runs on the event loop's default
            executor (the pipeline's thread pool).

            Inside a ``.to()`` region, the same per-worker pool rules apply as for a
            synchronous stage. In a production data loader whose per-batch work (a cache
            read, a transform and the collation) ran in one async stage around an
            awaited fetch, removing the stage's dedicated 1-thread executor, so that the
            work ran on the worker's shared pool, made the loader about 9.6% slower.

            Inside a :py:meth:`~spdl.pipeline.PipelineBuilder.to` worker region, each
            worker builds its own copy of the executor: a
            :py:class:`~concurrent.futures.ThreadPoolExecutor` (or, on Python 3.14+, an
            ``InterpreterPoolExecutor``) becomes a dedicated pool with the same
            ``max_workers`` in every worker, created on first use and shut down when the
            worker exits. Stages given the same executor object share one pool per worker,
            and such a stage does not count toward the size of the worker's shared thread
            pool. The executor must be freshly constructed (no work submitted); other
            executor types raise an error when the pipeline is built.

            A dedicated pool is worth trying when synchronous work in an async stage, or
            a CPU-heavy stage, competes with other stages for the shared pool and you
            have measured that this costs time; see :ref:`dedicated-stage-threads`.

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
            before the pipe operation is considered failure and the whole Pipeline is shutdown.
            When an int is provided, it specifies the maximum count of failures.
            When a Fraction is provided (e.g., Fraction(1, 10) for 10%), it specifies
            the maximum failure rate (failures / invocations).
            This overrides the value provided to the :py:meth:`~PipelineBuilder.build`
            method.

    Returns:
        The config object.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """

    if output_order not in ["completion", "input"]:
        raise ValueError(
            '`output_order` must be either "completion" or "input". '
            f"Found: {output_order}"
        )

    _type = _PipeType.Pipe if output_order == "completion" else _PipeType.OrderedPipe

    if isinstance(op, SupportsGetItem):
        # Note, if op is list/dict/tuple with a lot of elements, then
        # debug print on `_ProcessConfig` might produce extremely long string.
        # So it is important to extract the __getitem__ before it is passed to
        # `_ProcessConfig`.
        op = op.__getitem__

        # We could do the same for callable (__call__)
        # but usually callable class name contains readable information, so
        # we don't do that here. (it happens in to_async helper function)

    # After extracting __getitem__, op is now a callable.
    # We need to narrow the type for Pyre, since it can't infer that
    # SupportsGetItem.__getitem__ results in a callable.
    assert callable(op)
    callable_op: _TCallables[T, U] = op  # type: ignore[assignment]

    return PipeConfig(
        name=name or _get_op_name(callable_op),
        _type=_type,
        _args=_PipeArgs(
            op=callable_op,
            executor=executor,
            concurrency=concurrency,
        ),
        _max_failures=max_failures,
    )


class Collate(Generic[T], Aggregator):
    """Aggregator that collects items into batches of a specified size.

    This is a built-in :py:class:`Aggregator` implementation that batches
    incoming items into lists of size ``n``.

    When used with :py:func:`Aggregate`, it will:

    1. Accumulate items until ``n`` items are collected
    2. Return the batch as a list and reset the internal buffer
    3. On flush (stream end), return any remaining items if ``drop_last=False``

    The following construction of pipe are all equivalent

    - ``AggregateConfig(op=Collate(N))``
    - ``Aggregate(N)``
    - ``PipelineBuilder.aggregate(N)``

    Args:
        n: The number of items to collect before emitting a batch.

    Example:
        .. code-block:: python

            from spdl.pipeline import PipelineBuilder
            from spdl.pipeline.defs import Aggregate, Collate

            pipeline = (
                PipelineBuilder()
                .add_source(range(10))
                .pipe(Aggregate(Collate(3)))
                .add_sink(3)
                .build(num_threads=1)
            )

            # Output: [0, 1, 2], [3, 4, 5], [6, 7, 8], [9]
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self._vals: list[T] = []

    def accumulate(self, item: T) -> list[T] | None:
        """Add an item to the buffer and return a batch when full.

        Args:
            item: The item to add to the current batch.

        Returns:
            A list of ``n`` items when the batch is full, or ``None`` if
            more items are needed to complete the batch.
        """
        self._vals.append(item)

        if len(self._vals) >= self.n:
            ret, self._vals = self._vals, []
            return ret
        return None

    def flush(self) -> list[T] | None:
        """Return any remaining items in the buffer.

        This method is called when the stream ends and ``drop_last=False``.

        Returns:
            A list of remaining items if the buffer is non-empty,
            or ``None`` if the buffer is empty.
        """
        if self._vals:
            ret, self._vals = self._vals, []
            return ret
        return None

    def __repr__(self) -> str:
        return f"collate({self.n})"


def Aggregate(
    input: int | Aggregator,
    /,
    *,
    drop_last: bool = False,
) -> AggregateConfig[Any]:
    """Create a :py:class:`AggregateConfig` object for aggregation.

    The aggregation buffers the incoming items and emits once enough items are buffered.

    Args:
        input: Either an integer specifying the number of items to buffer, or an
            :py:class:`Aggregator` instance for custom aggregation logic.

            - If ``int``: Buffers that many items before emitting as a list.

            - If :py:class:`Aggregator`: Custom aggregation using the
              :py:meth:`~Aggregator.accumulate` and :py:meth:`~Aggregator.flush`
              methods. The :py:class:`Aggregator` abstraction handles EOF automatically,
              so you don't need to explicitly check for EOF markers in your implementation.

              The pipeline will call :py:meth:`~Aggregator.accumulate` for each item
              and :py:meth:`~Aggregator.flush` when the stream ends (if ``drop_last=False``).

        drop_last: Drop the last aggregation if incomplete.

            - When ``drop_last=False`` (default):
                - For ``int`` input: Emits the last batch even if it has fewer items
                - For :py:class:`Aggregator` input: Calls :py:meth:`~Aggregator.flush`
                  at EOF to emit remaining buffered items

            - When ``drop_last=True``:
                - For ``int`` input: Drops the last batch if it has fewer items
                - For :py:class:`Aggregator` input: Does NOT call
                  :py:meth:`~Aggregator.flush`, effectively dropping incomplete batches

    Returns:
        The config object.

    Example:
        Simple batching (buffering N items):

        .. code-block:: python

            from spdl.pipeline import PipelineBuilder

            # Buffer 3 items at a time
            pipeline = (
                PipelineBuilder()
                .add_source(range(10))
                .aggregate(3)
                .build()
            )
            # Produces: [0,1,2], [3,4,5], [6,7,8], [9]

            # Drop last incomplete batch
            pipeline = (
                PipelineBuilder()
                .add_source(range(10))
                .aggregate(3, drop_last=True)
                .build()
            )
            # Produces: [0,1,2], [3,4,5], [6,7,8]

        Custom aggregation using :py:class:`Aggregator`:

        .. code-block:: python

            from spdl.pipeline import PipelineBuilder
            from spdl.pipeline.defs import Aggregator

            class SizeBasedAggregator(Aggregator):
                '''Aggregate strings when total size exceeds threshold.'''
                def __init__(self, threshold: int):
                    self.threshold = threshold
                    self.buffer: list[str] = []
                    self.size = 0

                def accumulate(self, item: str) -> str | None:
                    self.buffer.append(item)
                    self.size += len(item)

                    if self.size >= self.threshold:
                        result = "".join(self.buffer)
                        self.buffer, self.size = [], 0
                        return result
                    return None

                def flush(self) -> str | None:
                    if self.buffer:
                        result = "".join(self.buffer)
                        self.buffer, self.size = [], 0
                        return result
                    return None

            pipeline = (
                PipelineBuilder()
                .add_source(["a", "bb", "ccc", "dddd", "e", "ff"])
                .aggregate(SizeBasedAggregator(threshold=10))
                .build()
            )

    .. seealso::

       :py:class:`Aggregator`
          Abstract base class for custom aggregation operations.

       :py:class:`Collate`
          The aggregator used when the input is integer.

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """
    op: Aggregator
    match input:
        case int():  # Standard batching
            op = Collate(input)
        case Aggregator():  # Custom aggregation
            op = input
        case _:
            raise TypeError(
                f"The `input` must be either int or Aggregator. Found: {type(input)}"
            )
    name = f"aggregate({op=}, {drop_last=})"
    return AggregateConfig(op=op, drop_last=drop_last, name=name)


def Disaggregate() -> DisaggregateConfig[Any]:
    """Create a :py:class:`DisaggregateConfig` object for disaggregation.

    The disaggregate slices the incoming list of items and yield them
    one by one.

    Returns:
        The config object.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.
    """
    return DisaggregateConfig(name="disaggregate")


_TPaths: TypeAlias = Sequence[
    Sequence[
        PipeConfig[Any, Any]
        | AggregateConfig[Any]
        | DisaggregateConfig[Any]
        | PathVariantsConfig[Any]
    ]
]


@overload
def PathVariants(
    router: _TItemRouter,
    paths: _TPaths,
    name: str | None = ...,
    *,
    batched: Literal[False] = ...,
) -> PathVariantsConfig[Any]: ...


@overload
def PathVariants(
    router: _TBatchRouter,
    paths: _TPaths,
    name: str | None = ...,
    *,
    batched: Literal[True],
) -> PathVariantsConfig[Any]: ...


def PathVariants(
    router: _TRouter,
    paths: _TPaths,
    name: str | None = None,
    batched: bool = False,
) -> PathVariantsConfig[Any]:
    """Create a :py:class:`PathVariantsConfig` for variant path routing.

    .. seealso::

       :ref:`Example: Pipeline definitions <example-pipeline-definitions>`
          Illustrates how to build a complex pipeline.

    Routes each incoming item to one of several processing paths based on
    a router function. Each path is an independent chain of pipe configs.
    The outputs of all paths are merged back into a single stream.

    This is useful when items need different processing depending on runtime
    conditions — e.g., routing cached items to a fast cache-read path while
    uncached items go through full data loading, or splitting between local
    and remote processing.

    With ``batched=True`` the routing is applied per batch instead of per item:
    the router receives a whole batch (a list) and returns one path index per
    element, the batch is partitioned into per-path sub-batches (each path's ops
    then operate on a list), and the sub-batches are concatenated back into one
    batch by the merge. This amortizes the per-item routing and fan-out/fan-in
    overhead over a whole batch — aggregate the source into batches upstream of
    the stage. Each path op receives and returns a ``list``; a path may drop
    elements by returning a shorter list, and must tolerate an empty input list
    (a path that received no elements for a given batch).

    .. versionchanged:: 0.6.0
       Fixed to work with a continuous source.

    .. versionadded:: 0.6.0
       The ``batched`` argument.

    Args:
        router: A callable that selects the path for each input. In per-item mode
            (default) it takes an item and returns an int index. In ``batched``
            mode it takes a batch (list) and returns a sequence of per-element int
            indices (one per item, same length as the batch). Every index must be
            in range ``[0, len(paths))``.
        paths: A sequence of paths. Each path is a sequence of pipe configs
            (:py:class:`PipeConfig`, :py:class:`AggregateConfig`,
            :py:class:`DisaggregateConfig`, or nested :py:class:`PathVariantsConfig`).
            :py:class:`SourceConfig` and :py:class:`SinkConfig` are not allowed.
        name: Optional name for the stage.
        batched: If True, route whole batches instead of single items (see above).

    Returns:
        The config object.

    Raises:
        ValueError: If ``router`` is not callable, ``paths`` is empty, or
            a path contains :py:class:`SourceConfig` or :py:class:`SinkConfig`.

    Example:

    .. code-block:: python

       from spdl.pipeline.defs import PathVariants, Pipe, PipelineConfig, SourceConfig, SinkConfig

       config = PipelineConfig(
           src=SourceConfig(items),
           pipes=[
               PathVariants(
                   router=lambda item: 0 if item in cache else 1,
                   paths=[
                       [Pipe(load_from_cache)],   # path 0: cache hit
                       [Pipe(load_from_source)],  # path 1: cache miss
                   ],
               ),
           ],
           sink=SinkConfig(buffer_size=10),
       )

    Batched routing (aggregate first; each path op takes and returns a list):

    .. code-block:: python

       config = PipelineConfig(
           src=SourceConfig(items),
           pipes=[
               Aggregate(64),
               PathVariants(
                   router=lambda batch: [0 if x in cache else 1 for x in batch],
                   paths=[
                       [Pipe(load_batch_from_cache)],   # path 0: cache hits
                       [Pipe(load_batch_from_source)],  # path 1: cache misses
                   ],
                   batched=True,
               ),
           ],
           sink=SinkConfig(buffer_size=10),
       )
    """
    return PathVariantsConfig(
        name=name or "path_variants",
        router=router,
        paths=tuple(tuple(p) for p in paths),
        batched=batched,
    )
