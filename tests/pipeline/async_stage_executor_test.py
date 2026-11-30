# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Executors of async stages, reached through ``run_in_stage_executor``."""

import asyncio
import multiprocessing as mp
import os
import threading
import time
import unittest
import warnings
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

from spdl.pipeline import (
    Pipeline,
    PipelineBuilder,
    PipelineFailure,
    run_in_stage_executor,
    run_pipeline_in_subprocess,
)
from spdl.pipeline._common._stage_executor import _STAGE_EXECUTOR
from spdl.pipeline._subprocess_pipeline_pool import _ProcessWorker
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

# A hang detector, not a latency bound: every region test spawns its own worker pool.
_TIMEOUT: float = 300.0

# The pipeline's thread pool names its threads with this prefix (see ``_build_pipeline``).
_SHARED_POOL_PREFIX: str = "spdl_worker_thread_"


class _Stamp:
    """A picklable item each step records ``(pid, thread name, thread ident)`` into."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.stamps: dict[str, tuple[int, str, int]] = {}
        self.executor_type: str = ""


def _record(item: _Stamp, key: str) -> _Stamp:
    thread = threading.current_thread()
    item.stamps[key] = (os.getpid(), thread.name, threading.get_ident())
    return item


async def astamp_a(item: _Stamp) -> _Stamp:
    await asyncio.sleep(0)
    item.executor_type = type(_STAGE_EXECUTOR.get()).__name__
    return await run_in_stage_executor(_record, item, "a")


async def astamp_b(item: _Stamp) -> _Stamp:
    await asyncio.sleep(0)
    return await run_in_stage_executor(_record, item, key="b")


def stamp_sync(item: _Stamp) -> _Stamp:
    return _record(item, "sync")


def _fail_on_odd(x: int) -> int:
    if x % 2:
        raise ValueError(f"odd item: {x}")
    return x


async def afail_on_odd(x: int) -> int:
    return await run_in_stage_executor(_fail_on_odd, x)


def _sleep_and_return(x: int) -> int:
    time.sleep(0.2)
    return x


async def aslow(x: int) -> int:
    return await run_in_stage_executor(_sleep_and_return, x)


def _items(n: int) -> list[_Stamp]:
    return [_Stamp(i) for i in range(n)]


def _run(pipeline: Pipeline[Any]) -> list[Any]:
    with pipeline.auto_stop():
        return list(pipeline.get_iterator(timeout=_TIMEOUT))


def _start_methods() -> list[str]:
    return [m for m in ("forkserver", "spawn") if m in mp.get_all_start_methods()]


def _worker_procs(pipeline: Pipeline[Any]) -> list[Any]:
    return [
        worker._proc
        for pool in pipeline._impl._pools
        for worker in pool._workers
        if isinstance(worker, _ProcessWorker)
    ]


def _idents_per_worker(
    results: Sequence[_Stamp], keys: Sequence[str]
) -> list[set[int]]:
    per_pid: dict[int, set[int]] = {}
    for item in results:
        for key in keys:
            pid, _, ident = item.stamps[key]
            per_pid.setdefault(pid, set()).add(ident)
    return list(per_pid.values())


def _region_pipeline(
    mp_context: str,
    *,
    first: Executor | None,
    second: Executor | None,
    max_workers: int = 2,
    n: int = 16,
) -> Pipeline[Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (
            PipelineBuilder()
            .add_source(_items(n))
            .to(
                ProcessPoolExecutorConfig(
                    max_workers=max_workers, mp_context=mp_context
                )
            )
            .pipe(astamp_a, concurrency=4, executor=first)
            .pipe(astamp_b, concurrency=4, executor=second)
            .to(MAIN_PROCESS)
            .add_sink(n)
            .build(num_threads=2)
        )


class RunInStageExecutorTest(unittest.TestCase):
    """``run_in_stage_executor`` in the main process."""

    def test_async_stage_runs_sync_work_on_its_executor(self) -> None:
        """The helper runs on the async stage's executor; a stage without one uses the pool."""
        executor = ThreadPoolExecutor(2, thread_name_prefix="stage_a")
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(_items(8))
                .pipe(astamp_a, concurrency=4, executor=executor)
                .pipe(astamp_b, concurrency=4)
                .add_sink(8)
                .build(num_threads=2)
            )
            results = _run(pipeline)
        finally:
            executor.shutdown()
        self.assertEqual(len(results), 8)
        for item in results:
            self.assertTrue(item.stamps["a"][1].startswith("stage_a_"))
            self.assertTrue(item.stamps["b"][1].startswith(_SHARED_POOL_PREFIX))
            self.assertEqual(item.executor_type, "ThreadPoolExecutor")

    def test_stage_executor_is_isolated_between_stages(self) -> None:
        """Each async stage sees only its own executor."""
        first = ThreadPoolExecutor(1, thread_name_prefix="first")
        second = ThreadPoolExecutor(1, thread_name_prefix="second")
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(_items(8))
                .pipe(astamp_a, concurrency=4, executor=first)
                .pipe(astamp_b, concurrency=4, executor=second)
                .pipe(stamp_sync)
                .add_sink(8)
                .build(num_threads=2)
            )
            results = _run(pipeline)
        finally:
            first.shutdown()
            second.shutdown()
        for item in results:
            self.assertTrue(item.stamps["a"][1].startswith("first_"))
            self.assertTrue(item.stamps["b"][1].startswith("second_"))
            self.assertTrue(item.stamps["sync"][1].startswith(_SHARED_POOL_PREFIX))

    def test_ordered_async_stage_uses_its_executor(self) -> None:
        """An ``output_order="input"`` async stage also sees its executor."""
        executor = ThreadPoolExecutor(1, thread_name_prefix="ordered")
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(_items(8))
                .pipe(astamp_a, concurrency=4, executor=executor, output_order="input")
                .add_sink(8)
                .build(num_threads=2)
            )
            results = _run(pipeline)
        finally:
            executor.shutdown()
        self.assertEqual([item.value for item in results], list(range(8)))
        for item in results:
            self.assertTrue(item.stamps["a"][1].startswith("ordered_"))

    def test_falls_back_to_loop_default_executor_outside_a_stage(self) -> None:
        """Outside a pipeline stage the helper runs on the loop's default executor."""

        async def main() -> tuple[Any, str]:
            loop = asyncio.get_running_loop()
            default = ThreadPoolExecutor(1, thread_name_prefix="loop_default")
            loop.set_default_executor(default)
            name = await run_in_stage_executor(lambda: threading.current_thread().name)
            return _STAGE_EXECUTOR.get(), name

        executor, name = asyncio.run(main())
        self.assertIsNone(executor)
        self.assertTrue(name.startswith("loop_default_"))

    def test_failure_propagates(self) -> None:
        """An exception raised on the stage executor fails the stage like an op error."""
        executor = ThreadPoolExecutor(1)
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(range(8))
                .pipe(afail_on_odd, concurrency=2, executor=executor)
                .add_sink(8)
                .build(num_threads=2, max_failures=0)
            )
            with self.assertRaises(PipelineFailure) as ctx:
                _run(pipeline)
        finally:
            executor.shutdown()
        causes = [repr(e.__cause__) for e in ctx.exception.exceptions]
        self.assertTrue(any("odd item" in c for c in causes), causes)

    def test_stop_mid_stream_returns(self) -> None:
        """Stopping while calls run on the stage executor completes and leaves it usable."""
        executor = ThreadPoolExecutor(2)
        try:
            pipeline = (
                PipelineBuilder()
                .add_source(range(1000))
                .pipe(aslow, concurrency=4, executor=executor)
                .add_sink(2)
                .build(num_threads=2)
            )
            with pipeline.auto_stop():
                it = pipeline.get_iterator(timeout=_TIMEOUT)
                next(it)
            self.assertEqual(executor.submit(int, "3").result(timeout=_TIMEOUT), 3)
        finally:
            executor.shutdown()


class RegionAsyncStageExecutorTest(unittest.TestCase):
    """Async-stage executors inside ``.to()`` worker regions."""

    def test_async_stage_executor_in_region(self) -> None:
        """Each worker runs the helper on its own pool, built from the stage's executor."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                pipeline = _region_pipeline(
                    mp_context,
                    first=ThreadPoolExecutor(1, thread_name_prefix="region_a"),
                    second=None,
                )
                results = _run(pipeline)
                self.assertEqual(len(results), 16)
                for item in results:
                    pid, name, _ = item.stamps["a"]
                    self.assertNotEqual(pid, os.getpid())
                    self.assertTrue(name.startswith("region_a_"), name)
                    self.assertTrue(item.stamps["b"][1].startswith(_SHARED_POOL_PREFIX))
                    # The worker resolved the proxy before making it the stage executor.
                    self.assertEqual(item.executor_type, "ThreadPoolExecutor")
                for idents in _idents_per_worker(results, ("a",)):
                    self.assertEqual(len(idents), 1)

    def test_shared_executor_is_one_pool_per_worker(self) -> None:
        """Two async stages given the same executor share one pool in each worker."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                executor = ThreadPoolExecutor(1, thread_name_prefix="shared")
                pipeline = _region_pipeline(mp_context, first=executor, second=executor)
                results = _run(pipeline)
                self.assertEqual(len(results), 16)
                for item in results:
                    for key in ("a", "b"):
                        self.assertTrue(item.stamps[key][1].startswith("shared_"))
                for idents in _idents_per_worker(results, ("a", "b")):
                    self.assertEqual(len(idents), 1)
                self.assertEqual(len(executor._threads), 0)

    def test_distinct_executors_are_distinct_pools(self) -> None:
        """Two different executors give two pools in each worker."""
        pipeline = _region_pipeline(
            "spawn",
            first=ThreadPoolExecutor(1, thread_name_prefix="first"),
            second=ThreadPoolExecutor(1, thread_name_prefix="second"),
        )
        results = _run(pipeline)
        for item in results:
            self.assertTrue(item.stamps["a"][1].startswith("first_"))
            self.assertTrue(item.stamps["b"][1].startswith("second_"))
        for idents in _idents_per_worker(results, ("a", "b")):
            self.assertEqual(len(idents), 2)

    def test_failure_reaches_parent(self) -> None:
        """An error on a region stage's executor fails the parent with ``max_failures=0``."""
        for mp_context in _start_methods():
            with self.subTest(mp_context=mp_context):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pipeline = (
                        PipelineBuilder()
                        .add_source(range(16))
                        .to(
                            ProcessPoolExecutorConfig(
                                max_workers=2, mp_context=mp_context
                            )
                        )
                        .pipe(
                            afail_on_odd, concurrency=2, executor=ThreadPoolExecutor(2)
                        )
                        .to(MAIN_PROCESS)
                        .add_sink(16)
                        .build(num_threads=2, max_failures=0)
                    )
                procs = _worker_procs(pipeline)
                with self.assertRaises(PipelineFailure) as ctx:
                    _run(pipeline)
                messages = "\n".join(str(e) for e in ctx.exception.exceptions)
                self.assertIn("odd item", messages)
                self.assertTrue(all(p.exitcode is not None for p in procs))

    def test_stop_mid_stream_exits_workers(self) -> None:
        """Stopping a region while calls run on the stage pool lets the workers exit."""
        pipeline = (
            PipelineBuilder()
            .add_source(range(1000), continuous=True)
            .to(ProcessPoolExecutorConfig(max_workers=2, mp_context="spawn"))
            .pipe(aslow, concurrency=4, executor=ThreadPoolExecutor(2))
            .to(MAIN_PROCESS)
            .add_sink(2)
            .build(num_threads=2)
        )
        procs = _worker_procs(pipeline)
        with pipeline.auto_stop():
            it = pipeline.get_iterator(timeout=_TIMEOUT)
            next(it)
        self.assertEqual(len(procs), 2)
        self.assertTrue(all(p.exitcode is not None for p in procs))

    def test_unsupported_executor_is_rejected(self) -> None:
        """A process pool on a region's async stage is rejected when building."""
        executor = ProcessPoolExecutor(1)
        try:
            with self.assertRaisesRegex(TypeError, "process-pool executor"):
                (
                    PipelineBuilder()
                    .add_source(range(4))
                    .to(ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn"))
                    .pipe(aslow, executor=executor)
                    .to(MAIN_PROCESS)
                    .add_sink(4)
                    .build(num_threads=2)
                )
        finally:
            executor.shutdown()

    def test_under_run_pipeline_in_subprocess(self) -> None:
        """Async-stage executors work inside and outside a region in a subprocess."""
        config = (
            PipelineBuilder()
            .add_source(_items(8))
            .pipe(astamp_b, executor=ThreadPoolExecutor(1, thread_name_prefix="outer"))
            .to(ProcessPoolExecutorConfig(max_workers=1, mp_context="spawn"))
            .pipe(astamp_a, executor=ThreadPoolExecutor(1, thread_name_prefix="inner"))
            .to(MAIN_PROCESS)
            .add_sink(8)
            .get_config()
        )
        results = list(
            run_pipeline_in_subprocess(config, num_threads=2, mp_context="spawn")
        )
        self.assertEqual(len(results), 8)
        for item in results:
            self.assertTrue(item.stamps["b"][1].startswith("outer_"))
            self.assertTrue(item.stamps["a"][1].startswith("inner_"))
