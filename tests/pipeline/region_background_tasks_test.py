# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Background tasks passed to ``.to()`` run in the nested pipeline of each region worker.

Modelled on ``region_hooks_test.py``: the worker is a separate process (or subinterpreter), so
the tasks write small JSON evidence files that the test reads back. The lifetime tests drive the
worker bodies directly, as ``subprocess_pipeline_pool_test.py`` does.
"""

import asyncio
import importlib
import json
import multiprocessing as mp
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from typing import Any

from parameterized import parameterized
from spdl.pipeline import BackgroundTask, Pipeline, PipelineBuilder
from spdl.pipeline._components import _EPOCH, _ITEM, _POOL_SHUTDOWN, _SESSION_END
from spdl.pipeline._subprocess_pipeline_pool import _run_continuous, _run_sessions
from spdl.pipeline.config import set_default_background_tasks
from spdl.pipeline.defs import (
    InterpreterPoolExecutorConfig,
    MAIN_PROCESS,
    Pipe,
    PipelineConfig,
    PlacementConfig,
    ProcessPoolExecutorConfig,
    SinkConfig,
    SourceConfig,
)

_START_METHODS: list[tuple[str]] = [
    (m,) for m in ("forkserver", "spawn") if m in mp.get_all_start_methods()
]

# Set by ``_init_worker`` (the region initializer) in each worker.
_INIT_TOKEN: str | None = None


def _init_worker(token: str) -> None:
    global _INIT_TOKEN
    _INIT_TOKEN = token


def add_one(x: int) -> int:
    time.sleep(0.01)
    return x + 1


def _write(evidence_dir: str, kind: str, record: dict[str, Any]) -> None:
    # Subinterpreter workers share the process, so the thread ID tells them apart.
    path = os.path.join(
        evidence_dir,
        f"{kind}-{os.getpid()}-{threading.get_native_id()}-{time.monotonic_ns()}.json",
    )
    with open(f"{path}.tmp", "w") as f:
        f.write(json.dumps({"kind": kind, "pid": os.getpid(), **record}))
    os.replace(f"{path}.tmp", path)


def _interpreter_id() -> int:
    try:
        interpreters = importlib.import_module("concurrent.interpreters")
    except ImportError:  # Python < 3.14
        return 0
    return interpreters.get_current().id


class _RecordingTask(BackgroundTask):
    """Records its start (with the initializer's state) and its cancellation to files."""

    def __init__(self, evidence_dir: str, label: str = "rec") -> None:
        self.evidence_dir = evidence_dir
        self.label = label

    async def run(self) -> None:
        _write(
            self.evidence_dir,
            "start",
            {
                "label": self.label,
                "init_token": _INIT_TOKEN,
                "thread": threading.current_thread().name,
                "interpreter": _interpreter_id(),
            },
        )
        try:
            while True:
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            _write(self.evidence_dir, "stop", {"label": self.label})
            raise


class _ListTask(BackgroundTask):
    """Records its start and cancellation in a list (for tasks run in this process)."""

    def __init__(self, events: list[str], label: str) -> None:
        self.events = events
        self.label = label

    async def run(self) -> None:
        self.events.append(f"start:{self.label}")
        try:
            while True:
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.events.append(f"stop:{self.label}")
            raise


class _FailingTask(BackgroundTask):
    async def run(self) -> None:
        raise RuntimeError("background task failure")


def _failing_factory() -> BackgroundTask:
    raise RuntimeError("background task factory failure")


def _run(pipeline: Pipeline[Any], timeout: float = 60.0) -> list[Any]:
    with pipeline.auto_stop():
        return list(pipeline.get_iterator(timeout=timeout))


def _read(evidence_dir: str) -> list[dict[str, Any]]:
    records = []
    for name in os.listdir(evidence_dir):
        if name.endswith(".json"):
            with open(os.path.join(evidence_dir, name)) as f:
                records.append(json.loads(f.read()))
    return records


def _await_records(
    evidence_dir: str, kind: str, count: int, timeout: float = 30.0
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while True:
        records = [r for r in _read(evidence_dir) if r["kind"] == kind]
        if len(records) >= count or time.monotonic() > deadline:
            return records
        time.sleep(0.02)


def _builder(
    n: int,
    pool: ProcessPoolExecutorConfig | InterpreterPoolExecutorConfig,
    background_tasks: list[Any],
    continuous: bool = False,
) -> PipelineBuilder[Any, Any]:
    return (
        PipelineBuilder()
        .add_source(range(n), continuous=continuous)
        .to(pool, background_tasks=background_tasks)
        .pipe(add_one, concurrency=2)
        .to(MAIN_PROCESS)
        .add_sink(n)
    )


def _process_pool(mp_context: str, max_workers: int = 2) -> ProcessPoolExecutorConfig:
    return ProcessPoolExecutorConfig(
        max_workers=max_workers,
        mp_context=mp_context,
        initializer=_init_worker,
        initargs=("initialized",),
    )


class RegionBackgroundTaskTest(unittest.TestCase):
    """Background tasks in process regions, end to end."""

    @parameterized.expand(_START_METHODS)
    def test_tasks_run_in_each_worker(self, mp_context: str) -> None:
        """Each worker runs every task on its event loop after the initializer, and cancels
        every instance it started."""
        n, max_workers = 32, 2
        with tempfile.TemporaryDirectory() as d:
            pipeline = _builder(
                n,
                _process_pool(mp_context, max_workers),
                [partial(_RecordingTask, d, "a"), partial(_RecordingTask, d, "b")],
            ).build(num_threads=4)
            self.assertEqual(sorted(_run(pipeline)), list(range(1, n + 1)))
            starts = _await_records(d, "start", 2 * max_workers)
            # The worker builds a nested pipeline for the stream, then one to wait for the next
            # stream or for shutdown, so each task starts once or twice per worker.
            stops = _await_records(d, "stop", len(starts))

        main_pid = os.getpid()
        self.assertEqual(len({r["pid"] for r in starts}), max_workers)
        for label in ("a", "b"):
            pids = [r["pid"] for r in starts if r["label"] == label]
            self.assertEqual(set(pids), {r["pid"] for r in starts})
            self.assertEqual(
                sorted(pids), sorted(r["pid"] for r in stops if r["label"] == label)
            )
        for r in starts:
            self.assertNotEqual(r["pid"], main_pid)
            self.assertEqual(r["init_token"], "initialized")
            # The nested pipeline's event loop, not a thread of their own.
            self.assertEqual(r["thread"], "spdl_event_loop_thread")

    @parameterized.expand(_START_METHODS)
    def test_continuous_region_tasks_live_for_the_worker(self, mp_context: str) -> None:
        """With a continuous source, the tasks start once per worker and keep running across
        epochs."""
        n, max_workers = 16, 2
        with tempfile.TemporaryDirectory() as d:
            pipeline = _builder(
                n,
                _process_pool(mp_context, max_workers),
                [partial(_RecordingTask, d)],
                continuous=True,
            ).build(num_threads=4)
            with pipeline.auto_stop():
                for _ in range(3):
                    self.assertEqual(
                        sorted(pipeline.get_iterator(timeout=60)), list(range(1, n + 1))
                    )
                starts = _await_records(d, "start", max_workers)
                stops = [r for r in _read(d) if r["kind"] == "stop"]
        self.assertEqual(len(starts), max_workers)
        self.assertEqual(len({r["pid"] for r in starts}), max_workers)
        self.assertEqual(stops, [])

    @parameterized.expand(_START_METHODS)
    def test_failures_do_not_fail_the_region(self, mp_context: str) -> None:
        """A raising factory or task is logged; the data and the other tasks are unaffected."""
        n = 16
        with tempfile.TemporaryDirectory() as d:
            pipeline = _builder(
                n,
                _process_pool(mp_context, max_workers=1),
                [_failing_factory, _FailingTask, partial(_RecordingTask, d)],
            ).build(num_threads=4)
            self.assertEqual(sorted(_run(pipeline)), list(range(1, n + 1)))
            starts = _await_records(d, "start", 1)
            stops = _await_records(d, "stop", len(starts))
        self.assertGreaterEqual(len(starts), 1)
        self.assertEqual(len(stops), len(starts))

    @parameterized.expand(_START_METHODS)
    def test_unpicklable_factory_is_rejected_at_build(self, mp_context: str) -> None:
        """A factory that cannot be pickled to the workers fails the build, naming it."""
        with self.assertRaisesRegex(TypeError, "not picklable"):
            _builder(4, _process_pool(mp_context), [lambda: _FailingTask()]).build(
                num_threads=4
            )


if sys.version_info >= (3, 14):

    class SubinterpreterRegionBackgroundTaskTest(unittest.TestCase):
        """Background tasks in a subinterpreter region (Python 3.14+)."""

        def test_tasks_run_in_each_subinterpreter_worker(self) -> None:
            """Each subinterpreter worker runs the task on its event loop; failing tasks and
            factories do not fail the region."""
            n, max_workers = 16, 2
            pool = InterpreterPoolExecutorConfig(
                max_workers=max_workers,
                initializer=_init_worker,
                initargs=("initialized",),
            )
            with tempfile.TemporaryDirectory() as d:
                pipeline = _builder(
                    n,
                    pool,
                    [partial(_RecordingTask, d), _FailingTask, _failing_factory],
                ).build(num_threads=4)
                self.assertEqual(sorted(_run(pipeline)), list(range(1, n + 1)))
                starts = _await_records(d, "start", max_workers)
                stops = _await_records(d, "stop", len(starts))
            self.assertEqual(len({r["interpreter"] for r in starts}), max_workers)
            self.assertEqual(len(stops), len(starts))
            for r in starts:
                self.assertEqual(r["pid"], os.getpid())
                self.assertEqual(r["init_token"], "initialized")
                self.assertEqual(r["thread"], "spdl_event_loop_thread")


async def _slow_identity(x: int) -> int:
    await asyncio.sleep(0.05)
    return x


def _sub_config() -> PipelineConfig[Any]:
    return PipelineConfig(
        src=SourceConfig([]), pipes=[Pipe(_slow_identity)], sink=SinkConfig(8)
    )


def _queue(*messages: tuple[int, Any]) -> "queue.Queue[Any]":
    q: queue.Queue[Any] = queue.Queue()
    for m in messages:
        q.put(m)
    return q


class WorkerLifetimeTest(unittest.TestCase):
    """Region background tasks live as long as the worker's nested pipeline."""

    def setUp(self) -> None:
        self.events: list[str] = []
        self.build_kwargs: dict[str, Any] = {
            "num_threads": 2,
            "background_tasks": [partial(_ListTask, self.events, "region")],
        }

    def test_non_continuous_tasks_start_and_stop_per_stream(self) -> None:
        """Each input stream, and the wait after the last one, builds a new nested pipeline,
        so the tasks restart at every stream boundary."""
        in_q = _queue(
            (_ITEM, [1, 2]),
            (_SESSION_END, None),
            (_ITEM, [3]),
            (_SESSION_END, None),
            (_POOL_SHUTDOWN, None),
        )
        _run_sessions(in_q, queue.Queue(), _sub_config(), self.build_kwargs, 1)
        self.assertEqual(self.events, ["start:region", "stop:region"] * 3)

    def test_continuous_tasks_run_across_epochs(self) -> None:
        """A continuous region builds its nested pipeline once, so the tasks run across
        epochs."""
        in_q = _queue(
            (_ITEM, [1, 2]),
            (_EPOCH, 0),
            (_ITEM, [3]),
            (_EPOCH, 1),
            (_POOL_SHUTDOWN, None),
        )
        _run_continuous(in_q, queue.Queue(), 0, _sub_config(), self.build_kwargs, 1)
        self.assertEqual(self.events, ["start:region", "stop:region"])

    def test_defaults_still_apply(self) -> None:
        """Tasks from ``set_default_background_tasks`` run beside the region's."""
        set_default_background_tasks([partial(_ListTask, self.events, "default")])
        self.addCleanup(set_default_background_tasks, None)
        in_q = _queue((_ITEM, [1]), (_SESSION_END, None), (_POOL_SHUTDOWN, None))
        _run_sessions(in_q, queue.Queue(), _sub_config(), self.build_kwargs, 1)
        # One stream, then the wait for shutdown.
        self.assertCountEqual(
            self.events,
            ["start:default", "start:region", "stop:default", "stop:region"] * 2,
        )


class PlacementBackgroundTaskConfigTest(unittest.TestCase):
    """Validation of the ``background_tasks`` region option."""

    def test_main_process_rejects_background_tasks(self) -> None:
        """``to(MAIN_PROCESS)`` opens no region, so background tasks there are an error."""
        with self.assertRaisesRegex(ValueError, "MAIN_PROCESS opens no region"):
            PipelineBuilder().add_source([]).to(
                MAIN_PROCESS, background_tasks=[_FailingTask]
            )

    def test_non_callable_is_rejected(self) -> None:
        """Every background task entry must be a callable factory."""
        with self.assertRaisesRegex(TypeError, "must be a callable"):
            PlacementConfig(
                target=ProcessPoolExecutorConfig(max_workers=1),
                background_tasks=[1],  # type: ignore[list-item]
            )

    def test_snapshot_and_repr(self) -> None:
        """The marker snapshots the factories and shows them in its repr only when set."""
        tasks = [_FailingTask]
        cfg = PlacementConfig(
            target=ProcessPoolExecutorConfig(max_workers=1), background_tasks=tasks
        )
        tasks.append(_FailingTask)
        self.assertEqual(cfg.background_tasks, (_FailingTask,))
        self.assertIn("background_tasks=", repr(cfg))
        self.assertNotIn(
            "background_tasks",
            repr(PlacementConfig(target=ProcessPoolExecutorConfig(max_workers=1))),
        )
