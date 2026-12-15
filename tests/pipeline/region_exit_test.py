# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Interpreter-exit teardown of a held `.to(ProcessPoolExecutorConfig)` region pipeline.

A held-but-unstopped pipeline is stopped at interpreter shutdown by the hook that
:py:meth:`Pipeline.start` registers. This exercises that for the worker-region topology: the
scenario holds a `.to()` region pipeline (mimicking a framework keeping the dataloader), iterates
a few items, and returns WITHOUT stopping. Run in a child process: the child must exit cleanly
rather than hang joining the region's still-running worker pool at shutdown.
"""

import contextlib
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable
from unittest import mock

from spdl.pipeline import (
    PipelineBuilder,
    run_in_stage_executor,
    run_pipeline_in_subprocess,
)
from spdl.pipeline._arena._region import _ArenaSendingQueue
from spdl.pipeline._components._subprocess_pipe import _abandon_undelivered_input
from spdl.pipeline._iter_utils._subprocess import _JOIN_TIMEOUT, _SHUTDOWN_TIMEOUT
from spdl.pipeline._subprocess_pipeline_pool import (
    _ProcessWorker,
    _SerializationFailureState,
    _SynchronousSerializationQueue,
)
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

# Strong reference that outlives the scenario function inside the child process.
_HELD: dict[str, object] = {}


def _double(x: int) -> int:
    return x * 2


def _scenario_to_region(mp_ctx: str) -> None:
    """Hold a `.to(ProcessPoolExecutorConfig)` region pipeline; never stop it."""
    p = (
        PipelineBuilder()
        .add_source(range(1000), continuous=True)
        .aggregate(8)
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_ctx))
        .pipe(_double)
        .to(MAIN_PROCESS)
        .add_sink(4)
        .build(num_threads=2)
    )
    _HELD["dl"] = p
    for i, _ in enumerate(p.get_iterator(timeout=60)):
        if i >= 10:
            break


def _scenario_dedicated_executor(mp_ctx: str) -> None:
    """Hold a region pipeline whose stage runs on its own executor; never stop it."""
    p = (
        PipelineBuilder()
        .add_source(range(1000), continuous=True)
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_ctx))
        .pipe(_double, concurrency=2, executor=ThreadPoolExecutor(2))
        .to(MAIN_PROCESS)
        .add_sink(4)
        .build(num_threads=2)
    )
    _HELD["dl"] = p
    for i, _ in enumerate(p.get_iterator(timeout=60)):
        if i >= 10:
            break


async def _adouble(x: int) -> int:
    return await run_in_stage_executor(_double, x)


def _scenario_async_stage_executor(mp_ctx: str) -> None:
    """Hold a region pipeline whose async stage has its own executor; never stop it."""
    p = (
        PipelineBuilder()
        .add_source(range(1000), continuous=True)
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_ctx))
        .pipe(_adouble, concurrency=4, executor=ThreadPoolExecutor(2))
        .to(MAIN_PROCESS)
        .add_sink(4)
        .build(num_threads=2)
    )
    _HELD["dl"] = p
    for i, _ in enumerate(p.get_iterator(timeout=60)):
        if i >= 10:
            break


def _wait_long(x: bytes) -> bytes:
    time.sleep(60)
    return x


def _scenario_full_worker_input(mp_ctx: str) -> None:
    """Hold a region pipeline whose busy workers leave their input pipes full; never stop it.

    Each item is larger than a pipe's buffer, so the feeder thread of a worker's input queue
    blocks writing the first item the worker does not read.
    """
    p = (
        PipelineBuilder()
        .add_source(bytes(1 << 20) for _ in range(16))
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_ctx))
        .pipe(_wait_long, concurrency=2)
        .to(MAIN_PROCESS)
        .add_sink(4)
        .build(num_threads=2)
    )
    _HELD["dl"] = p
    p.start()
    time.sleep(3)


def _echo(x: object) -> object:
    return x


# Items a worker returns before it blocks: more than the region's output path holds, so a
# closed subprocess is still handing results over, not waiting for one (SPDL terminates a
# subprocess that waits 3 s for an item instead of reading its abort command).
_ITEMS_BEFORE_BLOCKING = 8

# Items this worker process has received; each spawned worker has its own count.
_SEEN = 0


def _some_then_block(x: object) -> object:
    """Return this worker's first few items, then block, so it stops reading its input."""
    global _SEEN
    _SEEN += 1
    if _SEEN > _ITEMS_BEFORE_BLOCKING:
        time.sleep(60)
    return x


def _scenario_stopped_region(mp_ctx: str) -> None:
    """Hold a `.to(ProcessPoolExecutorConfig)` region pipeline stopped before exit."""
    p = (
        PipelineBuilder()
        .add_source(range(1000), continuous=True)
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_ctx))
        .pipe(_double)
        .to(MAIN_PROCESS)
        .add_sink(4)
        .build(num_threads=2)
    )
    _HELD["dl"] = p
    with p.auto_stop():
        for i, _ in enumerate(p.get_iterator(timeout=60)):
            if i >= 10:
                break


def _scenario_held_subprocess_pipeline(stderr_path: str, mp_ctx: str) -> None:
    """Hold a subprocess pipeline whose two region workers block; never close it.

    Its teardown then runs at interpreter exit, when no thread can be started.
    """
    with open(stderr_path, "w") as stderr:
        os.dup2(stderr.fileno(), 2)
    iterable = run_pipeline_in_subprocess(
        _region_config([bytes(1 << 20)] * 64, _some_then_block),
        num_threads=2,
        buffer_size=1,
        mp_context=mp_ctx,
    )
    _HELD["dl"] = iterable
    next(iter(iterable))


def _child_exit_code(
    scenario: Callable[[str], None], mp_ctx: str, timeout: float = 120.0
) -> int | None:
    """Run ``scenario`` in a child process; return its exit code, or None if it hung."""
    ctx: Any = mp.get_context(mp_ctx)
    proc = ctx.Process(target=scenario, args=(mp_ctx,))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        return None
    return proc.exitcode


class RegionInterpreterExitTest(unittest.TestCase):
    """A held, unstopped `.to()` region pipeline exits cleanly at interpreter exit."""

    @unittest.skipUnless(
        "forkserver" in mp.get_all_start_methods(),
        "forkserver start method is unavailable on this platform (e.g. Windows)",
    )
    def test_to_region_forkserver(self) -> None:
        """`.to(ProcessPoolExecutorConfig)` region pipeline exits cleanly (forkserver)."""
        exit_code = _child_exit_code(_scenario_to_region, "forkserver")
        self.assertIsNotNone(
            exit_code,
            "Child process hung (did not exit within timeout); the region worker pool "
            "likely blocked interpreter shutdown.",
        )
        self.assertEqual(exit_code, 0)

    def test_to_region_spawn(self) -> None:
        """`.to(ProcessPoolExecutorConfig)` region pipeline exits cleanly (spawn)."""
        exit_code = _child_exit_code(_scenario_to_region, "spawn")
        self.assertIsNotNone(
            exit_code,
            "Child process hung (did not exit within timeout); the region worker pool "
            "likely blocked interpreter shutdown.",
        )
        self.assertEqual(exit_code, 0)

    @unittest.skipUnless(
        "forkserver" in mp.get_all_start_methods(),
        "forkserver start method is unavailable on this platform (e.g. Windows)",
    )
    def test_full_worker_input_forkserver(self) -> None:
        """A region with full worker input pipes lets its process exit (forkserver)."""
        exit_code = _child_exit_code(_scenario_full_worker_input, "forkserver")
        self.assertIsNotNone(
            exit_code,
            "Child process hung (did not exit within timeout); multiprocessing's exit "
            "handler likely joined a queue feeder blocked on a worker's full pipe.",
        )
        self.assertEqual(exit_code, 0)

    def test_full_worker_input_spawn(self) -> None:
        """A region with full worker input pipes lets its process exit (spawn)."""
        exit_code = _child_exit_code(_scenario_full_worker_input, "spawn")
        self.assertIsNotNone(
            exit_code,
            "Child process hung (did not exit within timeout); multiprocessing's exit "
            "handler likely joined a queue feeder blocked on a worker's full pipe.",
        )
        self.assertEqual(exit_code, 0)

    def test_stopped_region_spawn(self) -> None:
        """A region pipeline stopped before its process returns exits cleanly (spawn)."""
        exit_code = _child_exit_code(_scenario_stopped_region, "spawn")
        self.assertIsNotNone(
            exit_code, "Child process hung after stopping its region pipeline."
        )
        self.assertEqual(exit_code, 0)

    def test_dedicated_executor_spawn(self) -> None:
        """A held region whose stage has its own executor exits cleanly (spawn)."""
        exit_code = _child_exit_code(_scenario_dedicated_executor, "spawn")
        self.assertIsNotNone(
            exit_code,
            "Child process hung; a region worker likely blocked joining the dedicated "
            "stage pool at shutdown.",
        )
        self.assertEqual(exit_code, 0)

    @unittest.skipUnless(
        "forkserver" in mp.get_all_start_methods(),
        "forkserver start method is unavailable on this platform (e.g. Windows)",
    )
    def test_dedicated_executor_forkserver(self) -> None:
        """A held region whose stage has its own executor exits cleanly (forkserver)."""
        exit_code = _child_exit_code(_scenario_dedicated_executor, "forkserver")
        self.assertIsNotNone(
            exit_code,
            "Child process hung; a region worker likely blocked joining the dedicated "
            "stage pool at shutdown.",
        )
        self.assertEqual(exit_code, 0)

    def test_async_stage_executor_spawn(self) -> None:
        """A held region whose async stage has its own executor exits cleanly (spawn)."""
        exit_code = _child_exit_code(_scenario_async_stage_executor, "spawn")
        self.assertIsNotNone(
            exit_code,
            "Child process hung; a region worker likely blocked joining the async "
            "stage's pool at shutdown.",
        )
        self.assertEqual(exit_code, 0)

    def test_held_subprocess_pipeline_spawn(self) -> None:
        """Catches a teardown at interpreter exit that stops no region worker because
        no new thread can be started then (spawn)."""
        with tempfile.TemporaryDirectory() as tmp:
            stderr_path = os.path.join(tmp, "stderr.txt")
            exit_code = _child_exit_code(
                partial(_scenario_held_subprocess_pipeline, stderr_path), "spawn"
            )
            with open(stderr_path) as f:
                stderr = f.read()
        self.assertEqual(exit_code, 0, stderr)
        self.assertNotIn("cannot schedule new futures", stderr)


# The subprocess is terminated once its join and the grace for a worker that has taken
# ABORT run out, so a close faster than this did not wait for that termination.
_TERMINATION_BOUND: float = _JOIN_TIMEOUT + _SHUTDOWN_TIMEOUT

_SUBPROCESS_LOGGER = "spdl.pipeline._iter_utils._subprocess"


@contextlib.contextmanager
def _recorded_worker_exit_codes() -> Iterator[list[int | None]]:
    """Record the exit code of each region worker process retired meanwhile."""
    exit_codes: list[int | None] = []
    stop = _ProcessWorker.stop

    def record(worker: _ProcessWorker) -> None:
        # Longer than ``stop``'s own join, so a slow exit on a loaded machine is not
        # recorded as a termination.
        worker._proc.join(30)
        exit_codes.append(worker._proc.exitcode)
        stop(worker)

    with mock.patch.object(_ProcessWorker, "stop", record):
        yield exit_codes


def _close(iterable: object) -> None:
    """Run the subprocess iterable's teardown, as dropping its last reference does."""
    # ``_finalizer`` is the iterable's teardown handle; there is no public close.
    iterable._finalizer()  # type: ignore[attr-defined]


def _region_config(source: Iterable[Any], stage: Callable[[Any], Any]) -> Any:
    """Return a config whose two spawn workers run ``stage``, read one item at a time."""
    return (
        PipelineBuilder()
        .add_source(source)
        .to(ProcessPoolExecutorConfig(max_workers=2, mp_context="spawn"))
        .pipe(stage)
        .to(MAIN_PROCESS)
        .add_sink(1)
        .get_config()
    )


class SubprocessRegionExitTest(unittest.TestCase):
    """A subprocess pipeline's region bridge does not hold its process's exit."""

    def test_a_completed_region_lets_every_worker_exit_on_its_own(self) -> None:
        """Catches a bridge that drops the messages its workers exit on: after a
        session that ends normally, every worker exits by itself at pool shutdown."""
        iterable = run_pipeline_in_subprocess(
            _region_config(range(64), _echo),
            num_threads=2,
            buffer_size=1,
            mp_context="spawn",
        )
        self.assertEqual(sorted(iterable), list(range(64)))
        with _recorded_worker_exit_codes() as exit_codes:
            with self.assertNoLogs(_SUBPROCESS_LOGGER, "WARNING"):
                _close(iterable)
        self.assertEqual(exit_codes, [0, 0])

    def test_workers_that_stopped_reading_do_not_hold_the_subprocess_exit(
        self,
    ) -> None:
        """Catches the bridge process waiting at exit to flush items into the input pipes
        of workers that no longer read them, until it is terminated.

        Each worker returns a few items and then blocks. The items are larger than a
        pipe's buffer, so the feeder of each worker's input queue blocks writing the items
        queued behind. The worker pool lives in this process, so its shutdown cannot
        release the subprocess's feeders.
        """
        iterable = run_pipeline_in_subprocess(
            _region_config([bytes(1 << 20)] * 64, _some_then_block),
            num_threads=2,
            buffer_size=1,
            mp_context="spawn",
        )
        next(iter(iterable))
        start = time.monotonic()
        with self.assertNoLogs(_SUBPROCESS_LOGGER, "WARNING"):
            _close(iterable)
        self.assertLess(time.monotonic() - start, _TERMINATION_BOUND)


def _synchronous_serialization(q: Any) -> Any:
    """Wrap ``q`` as a bridge does when the queue cannot report a feeder's pickling error."""
    failure = _SerializationFailureState(mock.Mock(), mock.Mock(), mock.Mock())
    return _SynchronousSerializationQueue(q, None, failure, "input", 0)


def _arena_sending(q: Any) -> Any:
    """Wrap ``q`` as a bridge does when the region's input goes through an arena."""
    return _ArenaSendingQueue(q, 0, mock.Mock())


class AbandonUndeliveredInputTest(unittest.TestCase):
    """A stopped bridge cancels the exit join of every input queue it holds."""

    def test_it_reaches_the_queue_inside_each_input_wrapper(self) -> None:
        """Catches an input-queue wrapper that hides ``cancel_join_thread``, which leaves
        that worker's queue to be flushed at exit."""
        wrappers: dict[str, Callable[[Any], Any]] = {
            "bare": lambda q: q,
            "synchronous serialization": _synchronous_serialization,
            "arena": _arena_sending,
            "arena around synchronous serialization": lambda q: _arena_sending(
                _synchronous_serialization(q)
            ),
        }
        for name, wrap in wrappers.items():
            with self.subTest(name):
                q = mp.get_context("spawn").Queue()
                try:
                    _abandon_undelivered_input([wrap(q)])
                    self.assertTrue(q._joincancelled)  # type: ignore[attr-defined]
                finally:
                    q.close()

    def test_a_queue_with_no_feeder_thread_is_left_alone(self) -> None:
        """Catches a call that fails on a queue with no ``cancel_join_thread``, such as
        a subinterpreter queue, bare or wrapped."""
        q = mock.Mock(spec=["put"])
        _abandon_undelivered_input(
            [q, _synchronous_serialization(q), _arena_sending(q)]
        )
        self.assertEqual(q.mock_calls, [])
