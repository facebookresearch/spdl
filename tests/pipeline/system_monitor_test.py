# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``SystemMonitor`` covers the process family from the main process, and runs inside region
workers through ``.to(background_tasks=...)``."""

import asyncio
import json
import multiprocessing as mp
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any
from unittest import mock

from parameterized import parameterized
from spdl.pipeline import (
    _sys_monitor,
    build_pipeline,
    Pipeline,
    PipelineBuilder,
    SystemMonitor,
    SystemStats,
)
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

_START_METHODS: list[tuple[str]] = [
    (m,) for m in ("forkserver", "spawn") if m in mp.get_all_start_methods()
]


def slow_add_one(x: int) -> int:
    time.sleep(0.01)
    return x + 1


def _run(pipeline: Pipeline[Any], timeout: float = 60.0) -> list[Any]:
    with pipeline.auto_stop():
        return list(pipeline.get_iterator(timeout=timeout))


def _region_builder(n: int, mp_context: str, **to_kwargs: Any) -> PipelineBuilder:
    return (
        PipelineBuilder()
        .add_source(range(n))
        .to(
            ProcessPoolExecutorConfig(max_workers=2, mp_context=mp_context), **to_kwargs
        )
        .pipe(slow_add_one, concurrency=2)
        .to(MAIN_PROCESS)
        .add_sink(n)
    )


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class SystemMonitorTest(unittest.TestCase):
    @parameterized.expand(_START_METHODS)
    def test_main_process_monitor_covers_region_workers(self, mp_context: str) -> None:
        """A main-process monitor reports the workers and their named threads."""
        n = 60
        samples: list[SystemStats] = []
        cfg = _region_builder(n, mp_context).get_config()
        pipeline = build_pipeline(
            cfg,
            num_threads=4,
            background_tasks=[
                partial(SystemMonitor, interval=0.1, callback=samples.append)
            ],
        )
        self.assertEqual(sorted(_run(pipeline)), list(range(1, n + 1)))

        self.assertTrue(samples)
        main_pid = os.getpid()
        last = max(samples, key=lambda s: len(s.processes))
        pids = {p.pid for p in last.processes}
        self.assertIn(main_pid, pids)
        # Two region workers (plus the forkserver, with that start method) below the main
        # process.
        self.assertGreaterEqual(len(pids - {main_pid}), 2)
        names = {(t.pid, t.name) for s in samples for t in s.threads}
        self.assertIn((main_pid, "spdl_event_loop"), names)
        worker_names = {name for pid, name in names if pid != main_pid}
        self.assertTrue(
            any(name.startswith("spdl_worker_t") for name in worker_names), worker_names
        )
        for s in samples:
            self.assertGreater(s.interval, 0)
            for p in s.processes:
                self.assertIsNotNone(p.utime)
                self.assertIsNotNone(p.rss)

    @parameterized.expand(_START_METHODS)
    def test_monitor_in_region_workers(self, mp_context: str) -> None:
        """A monitor in each worker writes a JSON-lines file for that worker."""
        n = 60
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sysmon-{pid}.jsonl")
            monitor = partial(SystemMonitor, interval=0.1, output_path=path)
            pipeline = _region_builder(n, mp_context, background_tasks=[monitor]).build(
                num_threads=4
            )
            self.assertEqual(sorted(_run(pipeline)), list(range(1, n + 1)))
            files = sorted(f for f in os.listdir(d) if f.endswith(".jsonl"))
            records = []
            for f in files:
                with open(os.path.join(d, f)) as fp:
                    records.extend(json.loads(line) for line in fp)

        # One file per worker, each monitoring that worker alone.
        self.assertEqual(len(files), 2)
        roots = {r["root_pid"] for r in records}
        self.assertEqual(len(roots), 2)
        self.assertNotIn(os.getpid(), roots)
        for r in records:
            self.assertEqual([p["pid"] for p in r["processes"]], [r["root_pid"]])

    def test_default_logs_summary_and_reports_on_cancel(self) -> None:
        """Without a callback, samples are logged, including the last partial one."""

        async def main() -> None:
            task = asyncio.create_task(SystemMonitor(interval=60).run())
            await asyncio.sleep(0.3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with self.assertLogs("spdl.pipeline._sys_monitor", level="INFO") as logs:
            asyncio.run(main())
        self.assertEqual(len(logs.records), 1)
        self.assertIn("SystemMonitor", logs.output[0])
        self.assertIn("faults minor", logs.output[0])

    def test_failed_samples_warn_once_and_continue(self) -> None:
        """A failing sample warns once per error type and sampling continues."""
        calls = []

        def failing_sample(self: object) -> None:
            calls.append(1)
            raise OSError("no /proc")

        async def main() -> None:
            task = asyncio.create_task(SystemMonitor(interval=0.05).run())
            await asyncio.sleep(0.4)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        _sys_monitor._warned.clear()
        with (
            mock.patch.object(_sys_monitor._Sampler, "sample", failing_sample),
            self.assertLogs("spdl.pipeline._sys_monitor", level="WARNING") as logs,
        ):
            asyncio.run(main())
        self.assertGreater(len(calls), 2)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("System sample failed", logs.output[0])

    def _run_monitor(
        self, default: ThreadPoolExecutor, **kwargs: Any
    ) -> tuple[str, list[str], int, int]:
        """Run a monitor on a loop whose default executor is ``default``, already started.

        Returns the loop's thread name, the threads that sampled, and the thread count while
        the monitor runs and after it stops.
        """
        sampled: list[str] = []
        real_sample = _sys_monitor._Sampler.sample

        def recording_sample(self: Any) -> Any:
            sampled.append(threading.current_thread().name)
            return real_sample(self)

        async def main() -> tuple[str, int, int]:
            asyncio.get_running_loop().set_default_executor(default)
            task = asyncio.create_task(SystemMonitor(interval=0.05, **kwargs).run())
            await asyncio.sleep(0.3)
            during = threading.active_count()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            return threading.current_thread().name, during, threading.active_count()

        with (
            mock.patch.object(_sys_monitor._Sampler, "sample", recording_sample),
            self.assertLogs("spdl.pipeline._sys_monitor", level="INFO"),
        ):
            loop_thread, during, after = asyncio.run(main())
        return loop_thread, sampled, during, after

    @staticmethod
    def _started_pool(prefix: str) -> ThreadPoolExecutor:
        pool = ThreadPoolExecutor(1, thread_name_prefix=prefix)
        pool.submit(lambda: None).result()  # start its thread before counting threads
        return pool

    def test_default_executor_and_no_threads_of_its_own(self) -> None:
        """By default the monitor samples on the loop's default executor, off the loop
        thread, and starts no thread or executor of its own."""
        default = self._started_pool("loop_default")
        try:
            before = threading.active_count()
            loop_thread, sampled, during, after = self._run_monitor(default)
        finally:
            default.shutdown()
        self.assertGreater(len(sampled), 2)
        self.assertNotIn(loop_thread, sampled)
        self.assertEqual({t.rsplit("_", 1)[0] for t in sampled}, {"loop_default"})
        self.assertEqual((during, after), (before, before))

    def test_given_executor_is_used_and_not_shut_down(self) -> None:
        """A given executor does the sampling, and stays usable after the monitor stops."""
        default = self._started_pool("loop_default")
        given = self._started_pool("given")
        try:
            before = threading.active_count()
            _, sampled, during, after = self._run_monitor(default, executor=given)
            self.assertEqual(given.submit(lambda: 42).result(), 42)
        finally:
            given.shutdown()
            default.shutdown()
        self.assertGreater(len(sampled), 2)
        self.assertEqual({t.rsplit("_", 1)[0] for t in sampled}, {"given"})
        self.assertEqual((during, after), (before, before))

    def test_output_file_mode(self) -> None:
        """A new output file is owner-read/write only; an existing file keeps its mode."""
        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as d:
                created = os.path.join(d, "new.jsonl")
                _sys_monitor._append(created, "a\n")
                existing = os.path.join(d, "existing.jsonl")
                with open(existing, "w") as f:
                    f.write("x\n")
                os.chmod(existing, 0o700)
                _sys_monitor._append(existing, "b\n")
                modes = (
                    stat.S_IMODE(os.stat(created).st_mode),
                    stat.S_IMODE(os.stat(existing).st_mode),
                )
                with open(existing) as f:
                    content = f.read()
        finally:
            os.umask(old_umask)
        self.assertEqual(modes, (0o600, 0o700))
        self.assertEqual(content, "x\nb\n")

    def test_invalid_interval(self) -> None:
        """A non-positive interval is rejected."""
        with self.assertRaises(ValueError):
            SystemMonitor(interval=0)


class NonLinuxTest(unittest.TestCase):
    def test_run_returns_with_a_warning_off_linux(self) -> None:
        """Off Linux, `run()` logs a warning and returns without sampling."""
        with (
            mock.patch.object(_sys_monitor.sys, "platform", "darwin"),
            mock.patch.object(_sys_monitor, "_Sampler") as sampler,
            self.assertLogs("spdl.pipeline._sys_monitor", level="WARNING") as logs,
        ):
            asyncio.run(asyncio.wait_for(SystemMonitor(interval=0.01).run(), 5))
        sampler.assert_not_called()
        self.assertIn("not sampling on darwin", logs.output[0])
