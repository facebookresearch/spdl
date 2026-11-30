# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Fuse each ``.to()`` execution region into one nested subprocess (or subinterpreter) pipeline.

A :py:class:`~spdl.pipeline.defs.PlacementConfig` marker (appended by
:py:meth:`~spdl.pipeline.PipelineBuilder.to`) designates where the stages that follow it run: a
subprocess/subinterpreter worker pool, or back in the main process. This module walks a config's
``pipes``, and replaces each maximal span of stages under a worker-pool target with a single
stage that executes the span as one nested :py:class:`~spdl.pipeline.Pipeline` inside the pool —
so the op→op handoff stays in the worker and intermediate values are never round-tripped (or
pickled) back to the main process.

Every stage in a region is carried into the worker, including
:py:class:`~spdl.pipeline.defs.AggregateConfig`,
:py:class:`~spdl.pipeline.defs.DisaggregateConfig`, and
:py:class:`~spdl.pipeline.defs.PathVariantsConfig`. Because the nested pipeline is built by the
normal :py:func:`~spdl.pipeline._build.build_pipeline`, no execution machinery is special-cased
here — only the segmentation on markers and the stage-executor rewrite.

A stage's live ``executor`` cannot cross the pickling boundary, so each stdlib thread /
interpreter pool executor in a region is replaced by an
:py:class:`~spdl.pipeline._executor_proxy._ExecutorProxy`. Each worker unpickles (or, with
``fork``, inherits) its own copy, builds a dedicated pool of the same size on first use, and
shuts it down when the worker exits.

The rewrite is a pure function over the stage configs (aside from spawning the worker pools),
which keeps the fusion policy easy to reason about and to test in isolation.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import warnings
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import replace
from functools import partial
from multiprocessing.reduction import ForkingPickler
from typing import Any, TypeVar

from spdl.pipeline._common._convert import (
    _is_async_callable,
    _is_coroutine_callable,
    _is_process_pool,
)
from spdl.pipeline._components import _get_global_id, _set_global_id
from spdl.pipeline._executor_proxy import _proxy_executor
from spdl.pipeline._subprocess_pipeline_pool import (
    _arena_resource_names,
    _borrow_arena_objects,
    _InterpreterBackend,
    _PoolBackend,
    _ProcessBackend,
    _SubprocessPipelinePool,
)
from spdl.pipeline.defs import (
    _MainProcess,
    _SubprocessPipelineConfig,
    _TStage,
    InterpreterPoolExecutorConfig,
    MergeConfig,
    PathVariantsConfig,
    PipeConfig,
    PipelineConfig,
    PlacementConfig,
    ProcessPoolExecutorConfig,
    SinkConfig,
    SourceConfig,
)

__all__ = [
    "_build_fused_stage_core",  # required for extending region API.
    "_fuse_marked_regions",
]

# Buffer size for the fused sub-pipeline's sink. Small: the worker drains it straight onto the
# result queue, so a deep buffer only adds latency.
_FUSED_SINK_BUFFER: int = 3

# Threads reserved in the fused sub-pipeline's pool for its source, on top of the region's op
# concurrency. The source blocks on the worker's input queue, so it must never compete with the
# ops for the last thread. See :py:func:`_build_fused_stage_core`.
_SOURCE_THREADS: int = 1
_StageT = TypeVar("_StageT", bound=_TStage)


def _has_continuous_source(config: PipelineConfig[Any]) -> bool:
    """Whether any source in the (possibly merged) config re-iterates continuously."""
    src = config.src
    if isinstance(src, SourceConfig):
        return src.continuous
    if isinstance(src, MergeConfig):
        return any(_has_continuous_source(plc) for plc in src.pipeline_configs)
    return False


def _region_executor(
    executor: Executor, stage: str, proxies: dict[int, tuple[Executor, Executor]]
) -> Executor:
    """Return the worker-side stand-in for a region stage's ``executor``.

    One proxy is made per distinct executor object, so stages sharing an executor share one
    pool inside each worker.
    """
    if (entry := proxies.get(id(executor))) is not None:
        return entry[1]
    if _is_process_pool(executor):
        raise TypeError(
            f"Stage {stage!r} in a `.to()` worker region has a process-pool executor "
            f"({type(executor).__name__}). Region workers cannot start process pools of "
            "their own. Put the stage in its own `.to(ProcessPoolExecutorConfig(...))` "
            "region, or give it a `ThreadPoolExecutor`."
        )
    proxy = _proxy_executor(executor)
    if proxy is None:
        raise TypeError(
            f"Stage {stage!r} in a `.to()` worker region has an unsupported executor "
            f"({type(executor).__name__}). Inside a region, `executor=` accepts a "
            "`concurrent.futures.ThreadPoolExecutor` (or, on Python 3.14+, an "
            "`InterpreterPoolExecutor`); each worker builds its own pool of the same size."
        )
    proxies[id(executor)] = (executor, proxy)
    return proxy


def _proxy_stage_executors(
    cfg: _StageT, proxies: dict[int, tuple[Executor, Executor]]
) -> _StageT:
    """Replace a stage's executor(s) with picklable proxies that each worker rebuilds.

    Recurses into a path-variants stage, so every branch pipe keeps its executor.
    """
    if isinstance(cfg, PipeConfig):
        executor = cfg._args.executor
        if executor is None:
            return cfg
        proxy = _region_executor(executor, cfg.name, proxies)
        return replace(cfg, _args=replace(cfg._args, executor=proxy))
    if isinstance(cfg, PathVariantsConfig):
        new_paths = tuple(
            tuple(_proxy_stage_executors(stage, proxies) for stage in path)
            for path in cfg.paths
        )
        return replace(cfg, paths=new_paths)
    return cfg


def _stage_concurrency(cfg: object) -> int:
    """Demand of a fused stage on the worker's shared thread pool: a pipe's ``concurrency``,
    the sum across every branch pipe of a path-variants stage (recursively) plus its router.
    Other stages contribute 0.

    An async pipe contributes 0: its ``concurrency`` bounds concurrent coroutines on the
    worker's event loop, which do not consume worker threads. A pipe with its own
    ``executor`` contributes 0 as well: it runs on that executor's dedicated pool.
    """
    if isinstance(cfg, PipeConfig):
        if _is_async_callable(cfg._args.op) or cfg._args.executor is not None:
            return 0
        return cfg._args.concurrency
    if isinstance(cfg, PathVariantsConfig):
        # A sync router is dispatched with ``run_in_executor``, so it occupies a worker thread
        # for the whole call and must be budgeted alongside the branches it feeds. The fan-in
        # merge needs nothing: it is pure async.
        router = 0 if _is_coroutine_callable(cfg.router) else 1
        return router + sum(_stage_concurrency(s) for path in cfg.paths for s in path)
    return 0


def _stage_name(cfg: object) -> str:
    return getattr(cfg, "name", type(cfg).__name__)


def _worker_initializer(
    global_id: int,
    user_initializer: Any,
    user_initargs: tuple[Any, ...],
) -> None:
    """Run inside each worker before the sub-pipeline is built.

    Aligns the worker's pipeline-id base with the parent so per-stage stats are attributed
    consistently, then runs the user's executor initializer (if any), preserving the side
    effects (e.g. dataset setup) the user attached to their pool.
    """
    _set_global_id(global_id)
    if user_initializer is not None:
        user_initializer(*user_initargs)


def _check_background_tasks_picklable(
    background_tasks: Sequence[Any], backend: _PoolBackend
) -> None:
    """Fail at build time, naming the factory, if it cannot reach the workers.

    Workers started with ``"fork"`` inherit the factories, so only the other start methods and
    subinterpreters need them to pickle. Without this check the error surfaces from the worker
    start-up, without saying which object failed.
    """
    if not background_tasks or not backend._pickles_worker_args():
        return
    for factory in background_tasks:
        try:
            ForkingPickler.dumps(factory)
        except Exception as e:
            raise TypeError(
                f"A region background task factory is not picklable: {factory!r}. With the "
                "'spawn' and 'forkserver' start methods and for subinterpreter regions, use "
                "a module-level class or function, or a `functools.partial` of one with "
                "picklable arguments."
            ) from e


def _warn_fork_with_threads(ctx: Any, stacklevel: int) -> None:
    if ctx.get_start_method() == "fork" and threading.active_count() > 1:
        warnings.warn(
            "Fusing subprocess pipeline stages with the 'fork' start method from a "
            "multi-threaded process can deadlock. Pass mp_context='spawn' or 'forkserver', "
            "or build the pipeline before other threads start.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )


def _build_fused_stage_core(
    stages: Sequence[_TStage],
    *,
    spec: ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig,
    backend: _PoolBackend,
    num_threads: int | None = None,
    report_stats_interval: float,
    fail_fast: bool,
    continuous: bool,
    input_buffer_size: int,
    output_buffer_size: int,
) -> tuple[_SubprocessPipelineConfig, _SubprocessPipelinePool]:
    """Build the worker pool and replacement stage for one ``.to()`` region.

    Pool parameters come from ``spec``. ``num_threads`` sizes each worker's shared thread
    pool; it defaults to the concurrency of synchronous stages without their own executor (at
    least one) plus one thread for the source. A stage's own thread / interpreter pool
    executor is rebuilt in each worker with its ``max_workers``.

    Raises:
        TypeError: A stage has an executor that cannot run inside a worker.
        ValueError: A stage's executor has already been used.
    """
    # ``+ _SOURCE_THREADS``: the nested pipeline's source is a *blocking* read of the worker's
    # input queue, dispatched onto the very same thread pool as the region's ops. Sizing that
    # pool by op concurrency alone lets the read occupy every thread, so the ops cannot drain
    # what the source produced and the worker wedges -- reliably so when the sum is 1, where
    # the single thread is either reading input or running an op, never both.
    if num_threads is None:
        num_threads = (
            max(1, sum(_stage_concurrency(s) for s in stages)) + _SOURCE_THREADS
        )
    max_workers = spec.max_workers or os.cpu_count() or 1
    proxies: dict[int, tuple[Executor, Executor]] = {}
    region_stages = [_proxy_stage_executors(s, proxies) for s in stages]
    sub_config: PipelineConfig[Any] = PipelineConfig(
        src=SourceConfig(
            []
        ),  # placeholder; the worker sets the real source per session
        pipes=region_stages,
        sink=SinkConfig(_FUSED_SINK_BUFFER),
    )
    build_kwargs: dict[str, Any] = {
        "num_threads": num_threads,
        "report_stats_interval": report_stats_interval,
    }
    if fail_fast:
        build_kwargs["max_failures"] = 0
    initializer = partial(
        _worker_initializer, _get_global_id(), spec.initializer, spec.initargs
    )
    # The region's background tasks join the nested pipeline's own (and the defaults from
    # ``set_default_background_tasks``), so they run on the worker's event loop for as long as
    # that pipeline runs.
    background_tasks = list(getattr(backend, "_background_tasks", ()))
    _check_background_tasks_picklable(background_tasks, backend)
    if background_tasks:
        build_kwargs["background_tasks"] = background_tasks
    pool = _SubprocessPipelinePool(
        backend,
        max_workers,
        sub_config,
        build_kwargs,
        initializer,
        (),
        continuous=continuous,
        input_buffer_size=input_buffer_size,
        output_buffer_size=output_buffer_size,
        input_arena=backend._input_arena,
        output_arena=backend._output_arena,
    )
    name = "subprocess_pipeline(" + "+".join(_stage_name(s) for s in stages) + ")"
    # Surface the transfer granularity in stats output; a buffered boundary changes how this
    # stage's queue occupancy should be read. Each direction appears only when it is not the
    # default, since the two are configured separately.
    sizes = [
        f"{label}={size}"
        for label, size in (("in", input_buffer_size), ("out", output_buffer_size))
        if size != 1
    ]
    if sizes:
        name += "[buffer_size " + " ".join(sizes) + "]"
    return _SubprocessPipelineConfig(name=name, handle=pool.make_handle()), pool


def _has_executor_markers(pipes: Sequence[object]) -> bool:
    """Whether ``pipes`` contains any ``.to()`` region marker."""
    return any(isinstance(p, PlacementConfig) for p in pipes)


def _validate_arena_boundaries(
    pipes: Sequence[object], identities: set[int], names: set[str]
) -> None:
    previous: (
        ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig | _MainProcess
    ) = _MainProcess()
    for marker in pipes:
        if not isinstance(marker, PlacementConfig):
            continue
        if marker.arena is not None:
            prior_process = isinstance(previous, ProcessPoolExecutorConfig)
            next_process = isinstance(marker.target, ProcessPoolExecutorConfig)
            if (
                isinstance(previous, InterpreterPoolExecutorConfig)
                or isinstance(marker.target, InterpreterPoolExecutorConfig)
                or not (prior_process or next_process)
            ):
                raise ValueError("Arena transport requires a process-region boundary")
            if prior_process and next_process:
                raise ValueError(
                    "Adjacent regions need an explicit MAIN_PROCESS boundary "
                    "and separate arena objects"
                )
            process = previous if prior_process else marker.target
            assert isinstance(process, ProcessPoolExecutorConfig)
            objects = _borrow_arena_objects(
                marker.arena, process.max_workers or os.cpu_count() or 1
            )
            for arena in objects:
                resources = _arena_resource_names(arena)
                if id(arena) in identities or names.intersection(resources):
                    raise ValueError(
                        "Ingress/egress and regions must borrow independent arena allocations"
                    )
                identities.add(id(arena))
                names.update(resources)
        previous = marker.target


def _fuse_marked_regions(
    config: PipelineConfig[Any],
    *,
    report_stats_interval: float = -1,
    fail_fast: bool = False,
    stacklevel: int = 3,
) -> tuple[PipelineConfig[Any], list[_SubprocessPipelinePool]]:
    """Fuse each ``.to()`` region into one subprocess-pipeline stage.

    Walks ``config.pipes`` tracking the current execution target set by
    :py:class:`~spdl.pipeline.defs.PlacementConfig` markers (a pipeline starts on the main
    process). Every maximal span of stages under a subprocess/subinterpreter target — pipes *and*
    the aggregate/disaggregate/path-variants stages between them — is replaced by a single stage
    that runs the span as one nested pipeline inside a worker pool. Main-process spans are kept
    unchanged, and the marker nodes themselves are dropped. The spawned pools are returned for the
    caller to reap at teardown; the input ``config`` is not mutated.

    This is a no-op (returns ``config`` and no pools) when there are no markers, so it is safe to
    run unconditionally.

    Args:
        config: The pipeline configuration to rewrite.
        report_stats_interval: Fallback stats interval for a region whose spec does not set one.
        fail_fast: Inherit a build-level zero failure limit in the worker pipeline.
        stacklevel: ``warnings.warn`` stack level measured at this function. The fork-with-threads
            warning is raised from the nested ``_flush`` closure (two frames deeper), so it uses
            ``stacklevel + 2``.

    Returns:
        A tuple ``(new_config, pools)``. ``pools`` is empty when no region is fused.
    """
    identities: set[int] = set()
    names: set[str] = set()

    def validate(node: PipelineConfig[Any]) -> None:
        _validate_arena_boundaries(node.pipes, identities, names)
        if isinstance(node.src, MergeConfig):
            for child in node.src.pipeline_configs:
                validate(child)

    validate(config)
    pipes = list(config.pipes)
    if not _has_executor_markers(pipes):
        return config, []

    continuous = _has_continuous_source(config)
    pools: list[_SubprocessPipelinePool] = []
    new_pipes: list[_TStage] = []
    target: ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig | _MainProcess = (
        _MainProcess()
    )
    # Tracked alongside ``target``: the marker that opens a region sizes the transfers into
    # it, and the marker that closes it sizes the results coming back. Adjacent regions each
    # get their own, and the marker between them sizes that single handoff for both sides.
    input_buffer_size: int = 1
    input_arena: object | None = None
    background_tasks: tuple[Any, ...] = ()
    region: list[_TStage] = []

    def _flush(output_buffer_size: int, output_arena: object | None = None) -> None:
        if not region:
            return
        backend: _PoolBackend
        if isinstance(target, ProcessPoolExecutorConfig):
            ctx = mp.get_context(target.mp_context)
            # +2, not +1: this runs inside the nested ``_flush`` closure, one frame deeper than
            # ``_fuse_marked_regions`` itself, so the warning still points at the user's call site.
            _warn_fork_with_threads(ctx, stacklevel + 2)
            backend = _ProcessBackend(ctx)
        elif isinstance(target, InterpreterPoolExecutorConfig):
            if sys.version_info < (3, 14):
                raise RuntimeError(
                    "Subinterpreter regions (`.to(InterpreterPoolExecutorConfig(...))`) require "
                    "Python 3.14 or later. Current version: "
                    f"{sys.version_info.major}.{sys.version_info.minor}"
                )
            backend = _InterpreterBackend()
        else:  # pragma: no cover -- a main-process target never accumulates a region
            raise AssertionError(f"Unexpected region target: {target!r}")
        backend._input_arena = input_arena
        backend._output_arena = output_arena
        backend._background_tasks = background_tasks
        fused, pool = target._build(
            region,
            backend,
            report_stats_interval,
            fail_fast,
            continuous,
            input_buffer_size,
            output_buffer_size,
        )
        pools.append(pool)
        new_pipes.append(fused)
        region.clear()

    try:
        for p in pipes:
            if isinstance(p, PlacementConfig):
                # ``p`` both closes the span under the previous target (so it sizes that
                # region's way out) and opens the next one (sizing its way in).
                _flush(p.buffer_size, p.arena)
                target = p.target
                input_buffer_size = p.buffer_size
                input_arena = p.arena
                background_tasks = tuple(p.background_tasks)
            elif isinstance(target, _MainProcess):
                new_pipes.append(p)
            else:
                region.append(p)
        # A region left open at the end has no closing marker to size its output; the
        # builder rejects that shape, so this only guards hand-built configs.
        _flush(1)
    except BaseException:
        # Reap any pools spawned before the failure; the caller never receives them to reap.
        for pool in pools:
            pool.shutdown()
        raise
    return replace(config, pipes=new_pipes), pools  # pyre-ignore[6]
