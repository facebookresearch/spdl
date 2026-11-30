# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Stage executors inside ``.to()`` worker regions.

A region stage's ``executor=`` is rebuilt in each worker as a dedicated pool of the same size.
Stages sharing one executor share one pool per worker, the worker's shared pool is sized
without those stages, and the dedicated pools are shut down when the worker exits.
"""

import multiprocessing as mp
import os
import pickle
import sys
import threading
import unittest
import warnings
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any
from unittest.mock import patch

from spdl.pipeline import (
    _fuse as _fuse_mod,
    build_pipeline,
    Pipeline,
    PipelineBuilder,
    PipelineFailure,
    PriorityThreadPoolExecutor,
    run_pipeline_in_subprocess,
)
from spdl.pipeline._executor_proxy import (
    _ExecutorProxy,
    _make_config_executors_picklable,
)
from spdl.pipeline._subprocess_pipeline_pool import (
    _ProcessBackend,
    _ProcessWorker,
    _shutdown_stage_executors,
)
from spdl.pipeline.defs import (
    Aggregate,
    InterpreterPoolExecutorConfig,
    MAIN_PROCESS,
    PathVariants,
    PathVariantsConfig,
    Pipe,
    PipelineConfig,
    PlacementConfig,
    ProcessPoolExecutorConfig,
    SinkConfig,
    SourceConfig,
)

# A hang detector, not a latency bound: every test spawns its own worker pool.
_TIMEOUT: float = 300.0

# The worker's shared pool names its threads with this prefix (see ``_build_pipeline``).
_SHARED_POOL_PREFIX: str = "spdl_worker_thread_"


class _Stamp:
    """A picklable item each stage records ``(pid, thread name, thread ident)`` into."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.stamps: dict[str, tuple[int, str, int]] = {}


def _record(item: _Stamp, key: str) -> _Stamp:
    thread = threading.current_thread()
    item.stamps[key] = (os.getpid(), thread.name, threading.get_ident())
    return item


def stamp_a(item: _Stamp) -> _Stamp:
    return _record(item, "a")


def stamp_b(item: _Stamp) -> _Stamp:
    return _record(item, "b")


def route_by_parity(item: _Stamp) -> int:
    return item.value % 2


def add_one(x: int) -> int:
    return x + 1


def fail_on_odd(x: int) -> int:
    if x % 2:
        raise ValueError(f"odd item: {x}")
    return x


def _worker_procs(pipeline: Pipeline[Any]) -> list[Any]:
    return [
        worker._proc
        for pool in pipeline._impl._pools
        for worker in pool._workers
        if isinstance(worker, _ProcessWorker)
    ]


def _items(n: int) -> list[_Stamp]:
    return [_Stamp(i) for i in range(n)]


def _run(pipeline: Pipeline[Any]) -> list[Any]:
    with pipeline.auto_stop():
        return list(pipeline.get_iterator(timeout=_TIMEOUT))


def _start_methods() -> list[str]:
    return [m for m in ("spawn", "fork") if m in mp.get_all_start_methods()]


def _region_pipeline(
    mp_context: str,
    *,
    max_workers: int = 1,
    first: Executor | None = None,
    second: Executor | None = None,
    n: int = 8,
) -> Pipeline[Any]:
    return (
        PipelineBuilder()
        .add_source(_items(n))
        .to(ProcessPoolExecutorConfig(max_workers=max_workers, mp_context=mp_context))
        .pipe(stamp_a, concurrency=2, executor=first)
        .pipe(stamp_b, concurrency=2, executor=second)
        .to(MAIN_PROCESS)
        .add_sink(n)
        .build(num_threads=2)
    )


def _path_variants_pipeline(mp_context: str) -> Pipeline[Any]:
    def branch(prefix: str) -> list[Any]:
        return [
            Pipe(stamp_a, executor=ThreadPoolExecutor(1, thread_name_prefix=prefix))
        ]

    return (
        PipelineBuilder()
        .add_source(_items(8))
        .to(ProcessPoolExecutorConfig(max_workers=1, mp_context=mp_context))
        .path_variants(route_by_parity, [branch("even"), branch("odd")])
        .to(MAIN_PROCESS)
        .add_sink(8)
        .build(num_threads=2)
    )


def _build(pipeline_fn: Any, *args: Any, **kwargs: Any) -> Pipeline[Any]:
    # ``fork`` from this multi-threaded test process emits a deadlock-risk warning; the
    # workers here only run the region loop, so the warning is noise for these tests.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pipeline_fn(*args, **kwargs)


def _idents_per_worker(
    results: Sequence[_Stamp], keys: Sequence[str]
) -> list[set[int]]:
    per_pid: dict[int, set[int]] = {}
    for item in results:
        for key in keys:
            pid, _, ident = item.stamps[key]
            per_pid.setdefault(pid, set()).add(ident)
    return list(per_pid.values())


class RegionStageExecutorTest(unittest.TestCase):
    """A region stage's executor runs it on a dedicated pool inside each worker."""

    def test_stage_runs_on_its_dedicated_pool(self) -> None:
        """A stage with ``executor=`` runs on that pool's threads in the worker."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                pipeline = _build(
                    _region_pipeline,
                    mp_context,
                    max_workers=2,
                    first=ThreadPoolExecutor(2, thread_name_prefix="dedicated"),
                )
                results = _run(pipeline)
                self.assertEqual(len(results), 8)
                for item in results:
                    pid_a, name_a, _ = item.stamps["a"]
                    pid_b, name_b, _ = item.stamps["b"]
                    self.assertNotEqual(pid_a, os.getpid())
                    self.assertEqual(pid_a, pid_b)
                    self.assertTrue(name_a.startswith("dedicated_"), name_a)
                    self.assertTrue(name_b.startswith(_SHARED_POOL_PREFIX), name_b)

    def test_shared_executor_is_one_pool_per_worker(self) -> None:
        """Stages given the same executor share one pool of that size in each worker."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                executor = ThreadPoolExecutor(1, thread_name_prefix="shared")
                pipeline = _build(
                    _region_pipeline,
                    mp_context,
                    max_workers=2,
                    first=executor,
                    second=executor,
                )
                results = _run(pipeline)
                self.assertEqual(len(results), 8)
                for item in results:
                    for key in ("a", "b"):
                        self.assertTrue(item.stamps[key][1].startswith("shared_"))
                # One thread per worker serves both stages: one pool of max_workers=1.
                for idents in _idents_per_worker(results, ("a", "b")):
                    self.assertEqual(len(idents), 1)

    def test_distinct_executors_are_distinct_pools(self) -> None:
        """Two different executors give two dedicated pools in each worker."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                pipeline = _build(
                    _region_pipeline,
                    mp_context,
                    first=ThreadPoolExecutor(1, thread_name_prefix="first"),
                    second=ThreadPoolExecutor(1, thread_name_prefix="second"),
                )
                results = _run(pipeline)
                self.assertEqual(len(results), 8)
                for item in results:
                    self.assertTrue(item.stamps["a"][1].startswith("first_"))
                    self.assertTrue(item.stamps["b"][1].startswith("second_"))
                for idents in _idents_per_worker(results, ("a", "b")):
                    self.assertEqual(len(idents), 2)

    def test_path_variant_branches_keep_their_executors(self) -> None:
        """Each path-variants branch runs on the executor its pipe was given."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                pipeline = _build(_path_variants_pipeline, mp_context)
                results = _run(pipeline)
                self.assertEqual(len(results), 8)
                for item in results:
                    prefix = "even_" if item.value % 2 == 0 else "odd_"
                    self.assertTrue(item.stamps["a"][1].startswith(prefix))

    def test_continuous_region_keeps_pool_across_epochs(self) -> None:
        """A continuous region reuses each worker's dedicated pool across epochs."""
        pipeline = (
            PipelineBuilder()
            .add_source(_items(8), continuous=True)
            .to(ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn"))
            .pipe(stamp_a, executor=ThreadPoolExecutor(1, thread_name_prefix="warm"))
            .to(MAIN_PROCESS)
            .add_sink(8)
            .build(num_threads=2)
        )
        idents: set[int] = set()
        with pipeline.auto_stop():
            for _ in range(2):
                results = list(pipeline.get_iterator(timeout=_TIMEOUT))
                self.assertEqual(len(results), 8)
                idents.update(item.stamps["a"][2] for item in results)
        self.assertEqual(len(idents), 1)

    def test_workers_exit_cleanly_after_stop(self) -> None:
        """Workers that built dedicated pools exit on their own when the region stops."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                executor = ThreadPoolExecutor(2, thread_name_prefix="dedicated")
                pipeline = _build(
                    _region_pipeline,
                    mp_context,
                    max_workers=2,
                    first=executor,
                    second=executor,
                )
                procs = _worker_procs(pipeline)
                self.assertEqual(len(procs), 2)
                self.assertEqual(len(_run(pipeline)), 8)
                # A worker wedged joining its pool threads would be terminated (negative
                # exit code) by the pool's bounded join instead of returning 0.
                self.assertEqual([p.exitcode for p in procs], [0, 0])
                # The parent never builds the pool it handed to the workers.
                self.assertEqual(len(executor._threads), 0)


class RegionStageExecutorFailureTest(unittest.TestCase):
    """An op failure on a dedicated pool is reported as it is on the worker's shared pool."""

    def _failing_region(
        self, mp_context: str, executor: Executor | None, **build_kwargs: Any
    ) -> Pipeline[Any]:
        return _build(
            lambda: (
                PipelineBuilder()
                .add_source(range(16))
                .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_context))
                .pipe(fail_on_odd, concurrency=2, executor=executor)
                .to(MAIN_PROCESS)
                .add_sink(16)
                .build(num_threads=2, **build_kwargs)
            )
        )

    def test_fail_fast_failure_reaches_parent(self) -> None:
        """With ``max_failures=0`` an op error in a dedicated-pool stage fails the parent."""
        for mp_context in _start_methods():
            for dedicated in (False, True):
                with self.subTest(mp_context=mp_context, dedicated=dedicated):
                    executor = ThreadPoolExecutor(1) if dedicated else None
                    pipeline = self._failing_region(
                        mp_context, executor, max_failures=0
                    )
                    procs = _worker_procs(pipeline)
                    # Bounded: a lost failure would surface as TimeoutError instead.
                    with self.assertRaises(PipelineFailure) as ctx:
                        with pipeline.auto_stop():
                            for _ in pipeline.get_iterator(timeout=60):
                                pass
                    messages = "\n".join(str(e) for e in ctx.exception.exceptions)
                    self.assertIn("odd item", messages)
                    self.assertTrue(all(p.exitcode is not None for p in procs))

    def test_tolerated_failures_match_shared_pool(self) -> None:
        """Under the default failure budget, failed items are dropped on either pool."""
        for mp_context in _start_methods():
            outputs = []
            for executor in (None, ThreadPoolExecutor(1)):
                pipeline = self._failing_region(mp_context, executor)
                procs = _worker_procs(pipeline)
                outputs.append(sorted(_run(pipeline)))
                self.assertEqual([p.exitcode for p in procs], [0, 0])
            with self.subTest(mp_context=mp_context):
                self.assertEqual(outputs[0], list(range(0, 16, 2)))
                self.assertEqual(outputs[1], outputs[0])


class RegionStageExecutorValidationTest(unittest.TestCase):
    """Executors a region worker cannot use are rejected when the pipeline is built."""

    def _build_region(self, executor: Executor) -> None:
        config = PipelineConfig(
            src=SourceConfig(range(4)),
            pipes=[
                PlacementConfig(
                    target=ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn")
                ),
                Pipe(add_one, executor=executor),
                PlacementConfig(target=MAIN_PROCESS),
            ],
            sink=SinkConfig(4),
        )
        build_pipeline(config, num_threads=2)

    def test_used_executor_is_rejected(self) -> None:
        """An executor that already ran work is rejected; the region needs a fresh one."""
        executor = ThreadPoolExecutor(1)
        try:
            executor.submit(add_one, 1).result(timeout=_TIMEOUT)
            with self.assertRaisesRegex(ValueError, "freshly constructed"):
                self._build_region(executor)
        finally:
            executor.shutdown()

    def test_process_pool_executor_is_rejected(self) -> None:
        """A process-pool executor cannot be started inside a region worker."""
        executor = ProcessPoolExecutor(1)
        try:
            with self.assertRaisesRegex(TypeError, "process-pool executor"):
                self._build_region(executor)
        finally:
            executor.shutdown()

    def test_unsupported_executor_is_rejected(self) -> None:
        """An executor the worker cannot rebuild raises instead of being dropped."""
        pool = PriorityThreadPoolExecutor(max_workers=1)
        try:
            with self.assertRaisesRegex(TypeError, "unsupported executor"):
                self._build_region(pool.get_executor())
        finally:
            pool.shutdown()

    def test_executor_outside_region_is_unchanged(self) -> None:
        """A main-process stage keeps using the live executor it was given."""
        executor = ThreadPoolExecutor(1, thread_name_prefix="main_stage")
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(_items(4))
                .pipe(stamp_a, executor=executor)
                .add_sink(4)
                .build(num_threads=1)
            )
            results = _run(pipeline)
            for item in results:
                self.assertEqual(item.stamps["a"][0], os.getpid())
                self.assertTrue(item.stamps["a"][1].startswith("main_stage_"))
        finally:
            executor.shutdown()


class RegionSharedPoolSizeTest(unittest.TestCase):
    """The worker's shared pool excludes stages that run on their own executor."""

    def _num_threads_for(self, stages: Sequence[Any]) -> int:
        with patch.object(_fuse_mod, "_SubprocessPipelinePool") as pool:
            _fuse_mod._build_fused_stage_core(
                stages,
                spec=ProcessPoolExecutorConfig(max_workers=1),
                backend=_ProcessBackend(mp.get_context("spawn")),
                report_stats_interval=-1.0,
                fail_fast=False,
                continuous=True,
                input_buffer_size=1,
                output_buffer_size=1,
            )
        return pool.call_args.args[3]["num_threads"]

    def test_stage_with_executor_is_excluded(self) -> None:
        """Only the stage without an executor (plus the source) sizes the shared pool."""
        stages = [
            Pipe(add_one, concurrency=4, executor=ThreadPoolExecutor(4)),
            Pipe(add_one, concurrency=2),
        ]
        self.assertEqual(self._num_threads_for(stages), 3)

    def test_shared_executor_is_excluded_once(self) -> None:
        """A dedicated executor shared by several stages adds nothing to the shared pool."""
        executor = ThreadPoolExecutor(2)
        stages = [
            Pipe(add_one, concurrency=2, executor=executor),
            Pipe(add_one, concurrency=2, executor=executor),
        ]
        # No shared-pool stage: the one-thread floor plus the source thread.
        self.assertEqual(self._num_threads_for(stages), 2)

    def test_path_variant_branch_with_executor_is_excluded(self) -> None:
        """A branch on its own executor is excluded; the sync router still counts."""
        stages = [
            PathVariants(
                route_by_parity,
                [
                    [Pipe(add_one, concurrency=3, executor=ThreadPoolExecutor(3))],
                    [Pipe(add_one, concurrency=2)],
                ],
            ),
        ]
        # router + the plain branch + the source
        self.assertEqual(self._num_threads_for(stages), 4)

    def test_region_config_carries_shared_proxies(self) -> None:
        """The worker config holds one proxy per distinct executor, branches included."""
        shared = ThreadPoolExecutor(2)
        other = ThreadPoolExecutor(1)
        stages = [
            Pipe(add_one, executor=shared),
            PathVariants(
                route_by_parity,
                [[Pipe(add_one, executor=shared)], [Pipe(add_one, executor=other)]],
            ),
            Aggregate(2),
        ]
        with patch.object(_fuse_mod, "_SubprocessPipelinePool") as pool:
            _fuse_mod._build_fused_stage_core(
                stages,
                spec=ProcessPoolExecutorConfig(max_workers=1),
                backend=_ProcessBackend(mp.get_context("spawn")),
                report_stats_interval=-1.0,
                fail_fast=False,
                continuous=False,
                input_buffer_size=1,
                output_buffer_size=1,
            )
        sub_config = pickle.loads(pickle.dumps(pool.call_args.args[2]))
        first = sub_config.pipes[0]._args.executor
        variants = sub_config.pipes[1]
        self.assertIsInstance(variants, PathVariantsConfig)
        branch_shared = variants.paths[0][0]._args.executor
        branch_other = variants.paths[1][0]._args.executor
        self.assertIsInstance(first, _ExecutorProxy)
        self.assertIs(first, branch_shared)
        self.assertIsInstance(branch_other, _ExecutorProxy)
        self.assertIsNot(first, branch_other)
        self.assertEqual(first._kwargs["max_workers"], 2)
        self.assertEqual(branch_other._kwargs["max_workers"], 1)


class WorkerStageExecutorShutdownTest(unittest.TestCase):
    """The worker shuts down every dedicated pool it built when its loop returns."""

    def test_built_pools_are_shut_down(self) -> None:
        """Each distinct proxy, branches included, is shut down and its threads joined."""
        shared = _ExecutorProxy(ThreadPoolExecutor, {"max_workers": 1})
        branch = _ExecutorProxy(ThreadPoolExecutor, {"max_workers": 1})
        unused = _ExecutorProxy(ThreadPoolExecutor, {"max_workers": 1})
        config = PipelineConfig(
            src=SourceConfig([]),
            pipes=[
                Pipe(add_one, executor=shared),
                Pipe(add_one, executor=shared),
                PathVariants(
                    route_by_parity,
                    [
                        [Pipe(add_one, executor=branch)],
                        [Pipe(add_one, executor=unused)],
                    ],
                ),
            ],
            sink=SinkConfig(1),
        )
        threads = []
        for proxy in (shared, branch):
            proxy.submit(add_one, 1).result(timeout=_TIMEOUT)
            executor = proxy._executor
            assert isinstance(executor, ThreadPoolExecutor)
            threads.extend(executor._threads)
        _shutdown_stage_executors(config)
        for thread in threads:
            self.assertFalse(thread.is_alive())
        for proxy in (shared, branch, unused):
            with self.assertRaises(RuntimeError):
                proxy.submit(add_one, 1)


class RegionExecutorProxyInputTest(unittest.TestCase):
    """A region stage given an executor proxy from an earlier rewrite keeps working."""

    def _fuse_one(self, executor: Executor) -> Any:
        with patch.object(_fuse_mod, "_SubprocessPipelinePool") as pool:
            _fuse_mod._build_fused_stage_core(
                [Pipe(add_one, executor=executor)],
                spec=ProcessPoolExecutorConfig(max_workers=1),
                backend=_ProcessBackend(mp.get_context("spawn")),
                report_stats_interval=-1.0,
                fail_fast=False,
                continuous=False,
                input_buffer_size=1,
                output_buffer_size=1,
            )
        return pool.call_args.args[2].pipes[0]._args.executor

    def test_unbuilt_proxy_is_copied(self) -> None:
        """An unbuilt proxy becomes a fresh proxy of the same executor type and size."""
        proxy = _ExecutorProxy(ThreadPoolExecutor, {"max_workers": 3})
        converted = self._fuse_one(proxy)
        self.assertIsInstance(converted, _ExecutorProxy)
        self.assertIsNot(converted, proxy)
        self.assertIs(converted._executor_class, ThreadPoolExecutor)
        self.assertEqual(converted._kwargs, {"max_workers": 3})

    def test_built_proxy_is_rejected(self) -> None:
        """A proxy that already built its executor is rejected like a used executor."""
        proxy = _ExecutorProxy(ThreadPoolExecutor, {"max_workers": 1})
        try:
            proxy.submit(add_one, 1).result(timeout=_TIMEOUT)
            with self.assertRaisesRegex(ValueError, "already been used"):
                self._fuse_one(proxy)
        finally:
            proxy.shutdown()

    def test_region_stage_executor_under_run_pipeline_in_subprocess(self) -> None:
        """A region stage's executor is honored when the pipeline runs in a subprocess."""
        config = (
            PipelineBuilder()
            .add_source(_items(8))
            .to(ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn"))
            .pipe(
                stamp_a, executor=ThreadPoolExecutor(1, thread_name_prefix="sub_region")
            )
            .to(MAIN_PROCESS)
            .add_sink(8)
            .get_config()
        )
        results = list(
            run_pipeline_in_subprocess(config, num_threads=2, mp_context="spawn")
        )
        self.assertEqual(len(results), 8)
        for item in results:
            self.assertTrue(item.stamps["a"][1].startswith("sub_region_"))


class SubprocessExecutorSharingTest(unittest.TestCase):
    """``run_pipeline_in_subprocess`` keeps a repeated executor as one shared pool."""

    def test_repeated_executor_becomes_one_proxy(self) -> None:
        """One proxy replaces an executor used by two pipes, and survives pickling."""
        executor = ThreadPoolExecutor(1)
        config = PipelineConfig(
            src=SourceConfig(range(4)),
            pipes=[Pipe(add_one, executor=executor), Pipe(add_one, executor=executor)],
            sink=SinkConfig(4),
        )
        new_config = pickle.loads(
            pickle.dumps(_make_config_executors_picklable(config))
        )
        first = new_config.pipes[0]._args.executor
        self.assertIsInstance(first, _ExecutorProxy)
        self.assertIs(first, new_config.pipes[1]._args.executor)

    def test_repeated_executor_runs_on_one_pool(self) -> None:
        """Two pipes sharing an executor run on one thread pool in the subprocess."""
        executor = ThreadPoolExecutor(1, thread_name_prefix="shared")
        config = (
            PipelineBuilder()
            .add_source(_items(8))
            .pipe(stamp_a, concurrency=2, executor=executor)
            .pipe(stamp_b, concurrency=2, executor=executor)
            .add_sink(8)
            .get_config()
        )
        results = list(
            run_pipeline_in_subprocess(config, num_threads=2, mp_context="spawn")
        )
        self.assertEqual(len(results), 8)
        idents = {item.stamps[key][2] for item in results for key in ("a", "b")}
        self.assertEqual(len(idents), 1)


if sys.version_info >= (3, 14):
    import concurrent.interpreters as interpreters
    from concurrent.futures.interpreter import (
        InterpreterPoolExecutor,
    )

    def stamp_region_interpreter(item: _Stamp) -> _Stamp:
        item.stamps["region"] = (interpreters.get_current().id, "", 0)
        return item

    def stamp_nested_interpreter(item: _Stamp) -> _Stamp:
        item.stamps["nested"] = (interpreters.get_current().id, "", 0)
        return item

    class SubinterpreterRegionStageExecutorTest(unittest.TestCase):
        """Stage executors inside a subinterpreter region (Python 3.14+)."""

        def test_thread_pool_in_subinterpreter_region(self) -> None:
            """A stage's ThreadPoolExecutor is rebuilt inside each subinterpreter worker."""
            executor = ThreadPoolExecutor(1, thread_name_prefix="interp_dedicated")
            pipeline = (
                PipelineBuilder()
                .add_source(_items(8))
                .to(InterpreterPoolExecutorConfig(max_workers=2))
                .pipe(stamp_a, executor=executor)
                .pipe(stamp_b, executor=executor)
                .to(MAIN_PROCESS)
                .add_sink(8)
                .build(num_threads=2)
            )
            results = _run(pipeline)
            self.assertEqual(len(results), 8)
            for item in results:
                for key in ("a", "b"):
                    self.assertTrue(item.stamps[key][1].startswith("interp_dedicated_"))
            self.assertEqual(len(executor._threads), 0)

        def test_interpreter_pool_in_subinterpreter_region(self) -> None:
            """A stage's InterpreterPoolExecutor runs it in a nested subinterpreter."""
            pipeline = (
                PipelineBuilder()
                .add_source(_items(4))
                .to(InterpreterPoolExecutorConfig(max_workers=1))
                .pipe(stamp_region_interpreter)
                .pipe(stamp_nested_interpreter, executor=InterpreterPoolExecutor(1))
                .to(MAIN_PROCESS)
                .add_sink(4)
                .build(num_threads=2)
            )
            results = _run(pipeline)
            self.assertEqual(len(results), 4)
            main_id = interpreters.get_current().id
            for item in results:
                region_id = item.stamps["region"][0]
                nested_id = item.stamps["nested"][0]
                self.assertNotEqual(region_id, main_id)
                self.assertNotIn(nested_id, (main_id, region_id))
