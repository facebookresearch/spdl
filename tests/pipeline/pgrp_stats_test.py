# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import asyncio
import multiprocessing
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

from spdl.pipeline._bg_task import BackgroundTask
from spdl.pipeline._pgrp_stats import (
    _collect_pgrp_stats,
    _NetworkBytes,
    _pgrp_monitor_subprocess,
    _PgrpStats,
    _read_file,
    _read_network_bytes,
    _read_pgrp_stats,
    _warned,
    ProcessGroupResourceUsage,
    ProcessGroupStatsMonitor,
)

_MODULE = "spdl.pipeline._pgrp_stats"


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class LiveProcMonitorTest(unittest.TestCase):
    """Integration test that reads real /proc data without mocking."""

    def test_read_pgrp_stats_returns_valid_data(self) -> None:
        """_read_pgrp_stats should find at least this process."""
        _warned.discard("proc_stat")
        _warned.discard("proc_io")
        _warned.discard("smaps_rollup")

        result = _read_pgrp_stats()
        self.assertGreaterEqual(result.num_procs, 1)
        self.assertGreaterEqual(result.cpu_usec, 0)
        self.assertGreaterEqual(result.rss_bytes, 0)
        self.assertGreaterEqual(result.disk_read_bytes, 0)
        self.assertGreaterEqual(result.disk_write_bytes, 0)
        # smaps_rollup should be available on modern Linux
        if result.pss_bytes is not None:
            self.assertGreater(result.pss_bytes, 0)
            self.assertIsNotNone(result.private_bytes)
            assert result.private_bytes is not None
            self.assertGreater(result.private_bytes, 0)

    def test_collect_pgrp_stats_returns_complete_snapshot(self) -> None:
        """_collect_pgrp_stats should return a fully populated snapshot."""
        script = textwrap.dedent("""
            import importlib
            import sys

            module = importlib.import_module(sys.argv[1])
            module.LiveProcMonitorTest()._assert_complete_snapshot()
        """)
        result = subprocess.run(
            [sys.executable, "-c", script, __name__],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            start_new_session=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def _assert_complete_snapshot(self) -> None:
        self.assertEqual(os.getpgrp(), os.getpid())
        result, cpu_usec, time_usec, net_rx, net_tx = _collect_pgrp_stats()
        self.assertIsInstance(result, ProcessGroupResourceUsage)
        self.assertEqual(result.pid, os.getpid())
        self.assertEqual(result.pgid, os.getpgrp())

        # First call: cpu_percent and net deltas should be None (no previous value).
        self.assertIsNone(result.cpu_percent)
        self.assertIsNotNone(cpu_usec)
        self.assertIsNotNone(result.rss_bytes)
        self.assertIsNotNone(result.num_procs)
        self.assertIsNone(result.net_rx_bytes)
        self.assertIsNone(result.net_tx_bytes)
        self.assertIsNotNone(net_rx)
        self.assertIsNotNone(net_tx)

        # Second call with prev values: cpu_percent and net deltas should be set.
        result2, _, _, _, _ = _collect_pgrp_stats(cpu_usec, time_usec, net_rx, net_tx)
        cpu_pct = result2.cpu_percent
        assert cpu_pct is not None
        self.assertGreaterEqual(cpu_pct, 0.0)
        rx = result2.net_rx_bytes
        assert rx is not None
        self.assertGreaterEqual(rx, 0)
        tx = result2.net_tx_bytes
        assert tx is not None
        self.assertGreaterEqual(tx, 0)

        # Sanity: at least one process (this one) should be counted.
        assert result.num_procs is not None
        self.assertGreaterEqual(result.num_procs, 1)
        # RSS must be positive for a running process.
        assert result.rss_bytes is not None
        self.assertGreater(result.rss_bytes, 0)


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class CollectPgrpStatsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = _PgrpStats(
            cpu_usec=2_000_000,
            rss_bytes=4096,
            pss_bytes=2048,
            private_bytes=1024,
            disk_read_bytes=100,
            disk_write_bytes=200,
            num_procs=2,
        )
        self.enterContext(patch(f"{_MODULE}._read_pgrp_stats", return_value=self.stats))
        self.enterContext(
            patch(
                f"{_MODULE}._read_network_bytes",
                return_value=_NetworkBytes(rx_bytes=300, tx_bytes=400),
            )
        )
        self.clock = self.enterContext(patch("time.monotonic", return_value=2.0))

    def test_first_snapshot_has_no_cpu_or_network_deltas(self) -> None:
        """The first snapshot supplies cumulative counters without inventing deltas."""
        usage, cpu, timestamp, rx, tx = _collect_pgrp_stats()
        self.assertIsNone(usage.cpu_percent)
        self.assertIsNone(usage.net_rx_bytes)
        self.assertIsNone(usage.net_tx_bytes)
        self.assertEqual((cpu, timestamp, rx, tx), (2_000_000, 2_000_000, 300, 400))

    def test_cpu_delta_preserves_zero_and_multicore_utilization(self) -> None:
        """Valid CPU deltas include idle intervals and values above one core."""
        for previous, expected in (
            (2_000_000, 0.0),
            (1_500_000, 50.0),
            (500_000, 150.0),
        ):
            with self.subTest(previous=previous):
                usage, *_ = _collect_pgrp_stats(previous, 1_000_000)
                self.assertEqual(usage.cpu_percent, expected)

    def test_cpu_counter_decrease_rebases_without_losing_snapshot(self) -> None:
        """A lost process invalidates one CPU interval, then the new baseline recovers."""
        self.stats.cpu_usec = 1_000_000
        self.stats.num_procs = 1
        usage, cpu, timestamp, rx, tx = _collect_pgrp_stats(
            2_000_000, 1_000_000, 100, 200
        )
        self.assertIsNone(usage.cpu_percent)
        self.assertEqual((cpu, timestamp), (1_000_000, 2_000_000))
        self.assertEqual(usage.num_procs, 1)
        self.assertEqual(usage.rss_bytes, 4096)
        self.assertEqual(usage.disk_read_bytes, 100)
        self.assertEqual(usage.disk_write_bytes, 200)
        self.assertEqual((usage.net_rx_bytes, usage.net_tx_bytes), (200, 200))
        self.stats.cpu_usec = 1_500_000
        self.clock.return_value = 3.0
        recovered, *_ = _collect_pgrp_stats(cpu, timestamp, rx, tx)
        self.assertEqual(recovered.cpu_percent, 50.0)

    def test_missing_cpu_or_time_baseline_has_no_percentage(self) -> None:
        """A CPU interval requires both counters and a prior timestamp."""
        for cpu, timestamp in ((None, 1_000_000), (2_000_000, None)):
            with self.subTest(cpu=cpu, timestamp=timestamp):
                usage, *_ = _collect_pgrp_stats(cpu, timestamp)
                self.assertIsNone(usage.cpu_percent)

    def test_nonpositive_elapsed_time_has_no_percentage(self) -> None:
        """Equal or reversed timestamps cannot produce a meaningful CPU percentage."""
        for timestamp in (2_000_000, 3_000_000):
            with self.subTest(timestamp=timestamp):
                usage, *_ = _collect_pgrp_stats(1_000_000, timestamp)
                self.assertIsNone(usage.cpu_percent)


class ReadFileTest(unittest.TestCase):
    def test_read_existing_file(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("hello\n")
            f.flush()
            result = _read_file(f.name)
        self.assertEqual(result, "hello")
        os.unlink(f.name)

    def test_read_nonexistent_file(self) -> None:
        result = _read_file("/nonexistent/path/file.txt")
        self.assertIsNone(result)


class ReadNetworkTest(unittest.TestCase):
    @patch(f"{_MODULE}._read_file")
    def test_network_bytes(self, mock_read: MagicMock) -> None:
        mock_read.return_value = (
            "Inter-|   Receive                                                |  Transmit\n"  # noqa: B950
            " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"  # noqa: B950
            "    lo: 1000       10    0    0    0     0          0         0     2000      20    0    0    0     0       0          0\n"  # noqa: B950
            "  eth0: 5000       50    0    0    0     0          0         0     3000      30    0    0    0     0       0          0\n"  # noqa: B950
            "  eth1: 7000       70    0    0    0     0          0         0     4000      40    0    0    0     0       0          0"  # noqa: B950
        )
        result = _read_network_bytes()
        # lo is excluded; eth0 + eth1
        self.assertEqual(result.rx_bytes, 12000)
        self.assertEqual(result.tx_bytes, 7000)

    @patch(f"{_MODULE}._read_file")
    def test_network_file_missing(self, mock_read: MagicMock) -> None:
        mock_read.return_value = None
        result = _read_network_bytes()
        self.assertEqual(result.rx_bytes, 0)
        self.assertEqual(result.tx_bytes, 0)

    @patch(f"{_MODULE}._read_file")
    def test_network_malformed_line_raises(self, mock_read: MagicMock) -> None:
        mock_read.return_value = (
            "Inter-|   Receive\n"
            " face |bytes\n"
            "  eth0: bad 0 0 0 0 0 0 0 also_bad 0 0 0 0 0 0 0\n"
        )
        with self.assertRaises(RuntimeError, msg="Failed to parse /proc/net/dev"):
            _read_network_bytes()


def _stat(
    pid: int, comm: str, ppid: int, pgid: int, utime: int, stime: int, rss: int
) -> str:
    # Fields 3.. : state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt
    # utime stime cutime cstime priority nice num_threads itrealvalue starttime vsize rss
    return (
        f"{pid} ({comm}) S {ppid} {pgid} {pgid} 0 -1 0 0 0 0 0 {utime} {stime} 0 0 20 0 1 "
        f"0 0 0 {rss}\n"
    )


class _FakeProc:
    """A fake ``/proc`` tree for the process-group reader."""

    def __init__(self, root: str) -> None:
        self.root = root

    def write(self, rel: str, content: str) -> None:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)

    def add(self, pid: int, stat: str, **files: str) -> None:
        self.write(f"{pid}/stat", stat)
        self.write(f"{pid}/task/{pid}/stat", stat)
        for name, content in files.items():
            self.write(f"{pid}/{name}", content)


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class ReadPgrpStatsTest(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.proc = _FakeProc(d.name)
        self.enterContext(patch(f"{_MODULE}._PROC_ROOT", d.name))
        self.enterContext(patch(f"{_MODULE}.os.getpgrp", return_value=1000))

    def test_sums_processes_in_same_pgrp(self) -> None:
        self.proc.add(
            101,
            _stat(101, "python3", 1, 1000, 100, 50, 2000),
            smaps_rollup="00400000-ffffffff ---p 00000000 00:00 0  [rollup]\nRss: 8000 kB\n"
            "Pss: 6000 kB\nPrivate_Clean: 3000 kB\nPrivate_Dirty: 2000 kB\n",
            io="rchar: 1000\nwchar: 2000\nread_bytes: 4096\nwrite_bytes: 8192\n",
        )
        self.proc.add(
            102,
            _stat(102, "worker (x)", 1, 1000, 200, 75, 3000),
            smaps_rollup="Pss: 9000 kB\nPrivate_Clean: 5000 kB\nPrivate_Dirty: 3000 kB\n",
            io="read_bytes: 1024\nwrite_bytes: 2048\n",
        )
        self.proc.add(
            103, _stat(103, "other", 1, 9999, 999, 999, 9999)
        )  # another group
        self.proc.write("not_a_pid/stat", "ignored")

        result = _read_pgrp_stats()

        from spdl.pipeline._pgrp_stats import _get_page_size, _get_sc_clk_tck

        self.assertEqual(result.cpu_usec, 425 * 1_000_000 // _get_sc_clk_tck())
        self.assertEqual(result.rss_bytes, 5000 * _get_page_size())
        self.assertEqual(result.pss_bytes, 15000 * 1024)
        self.assertEqual(result.private_bytes, 13000 * 1024)
        self.assertEqual(result.disk_read_bytes, 5120)
        self.assertEqual(result.disk_write_bytes, 10240)
        self.assertEqual(result.num_procs, 2)

    def test_no_process_raises(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Failed to scan"):
            _read_pgrp_stats()

    def test_missing_io_and_smaps_file(self) -> None:
        """Disk IO is 0 and PSS/private are None when files are unreadable."""
        self.proc.add(101, _stat(101, "python3", 1, 1000, 100, 50, 2000))
        result = _read_pgrp_stats()
        self.assertEqual(result.disk_read_bytes, 0)
        self.assertEqual(result.disk_write_bytes, 0)
        self.assertIsNone(result.pss_bytes)
        self.assertIsNone(result.private_bytes)
        self.assertEqual(result.num_procs, 1)

    def test_malformed_stat_is_skipped(self) -> None:
        self.proc.add(101, "malformed content")
        self.proc.add(102, _stat(102, "python3", 1, 1000, 200, 75, 3000))
        self.assertEqual(_read_pgrp_stats().num_procs, 1)

    def test_new_member_is_found_on_the_next_call(self) -> None:
        self.proc.add(101, _stat(101, "python3", 1, 1000, 1, 1, 1))
        self.assertEqual(_read_pgrp_stats().num_procs, 1)
        self.proc.add(102, _stat(102, "worker", 101, 1000, 1, 1, 1))
        self.assertEqual(_read_pgrp_stats().num_procs, 2)


class ProcessGroupStatsMonitorClassTest(unittest.TestCase):
    def test_is_background_task(self) -> None:
        monitor = ProcessGroupStatsMonitor(callback=AsyncMock())
        self.assertIsInstance(monitor, BackgroundTask)


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class ProcessGroupStatsMonitorSubprocessTest(unittest.TestCase):
    def setUp(self) -> None:
        # The test runner may not be a process-group leader; act as one.
        patcher = patch(f"{_MODULE}.os.getpgrp", return_value=os.getpid())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_monitor_spawns_and_cancels_subprocess(self) -> None:
        """Verify the monitor spawns a subprocess and terminates it on cancel."""
        mock_proc = MagicMock(spec=multiprocessing.Process)
        mock_proc.pid = 12345
        mock_proc.is_alive.side_effect = [True, True, False]

        mock_ctx: MagicMock = MagicMock()
        mock_ctx.Process.return_value = mock_proc

        async def run_monitor() -> None:
            monitor = ProcessGroupStatsMonitor(
                callback=AsyncMock(), mp_context=mock_ctx
            )
            task = asyncio.create_task(monitor.run())
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(run_monitor())

        mock_proc.start.assert_called_once()
        mock_proc.terminate.assert_called_once()
        mock_proc.join.assert_called()

    def test_monitor_warns_on_unexpected_exit(self) -> None:
        """Verify warning is logged when the subprocess exits unexpectedly."""
        mock_proc = MagicMock(spec=multiprocessing.Process)
        mock_proc.pid = 12345
        mock_proc.exitcode = 1
        mock_proc.is_alive.return_value = False

        mock_ctx: MagicMock = MagicMock()
        mock_ctx.Process.return_value = mock_proc

        async def run_monitor() -> None:
            monitor = ProcessGroupStatsMonitor(
                callback=AsyncMock(), mp_context=mock_ctx
            )
            await monitor.run()

        with self.assertLogs(_MODULE, level="WARNING") as cm:
            asyncio.run(run_monitor())

        exit_warnings = [m for m in cm.output if "exited unexpectedly" in m]
        self.assertEqual(len(exit_warnings), 1)
        self.assertIn("exit code 1", exit_warnings[0])

    def test_non_leader_skips_monitor(self) -> None:
        """A process that is not the process-group leader does not spawn the monitor."""
        mock_ctx: MagicMock = MagicMock()
        monitor = ProcessGroupStatsMonitor(callback=AsyncMock(), mp_context=mock_ctx)

        with (
            patch(f"{_MODULE}.os.getpgrp", return_value=os.getpid() + 1),
            self.assertLogs(_MODULE, level="INFO") as cm,
        ):
            asyncio.run(monitor.run())

        mock_ctx.Process.assert_not_called()
        self.assertTrue(
            any("not the process-group leader" in m for m in cm.output), cm.output
        )


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class PgrpMonitorSubprocessFunctionTest(unittest.TestCase):
    @patch(f"{_MODULE}._collect_pgrp_stats")
    def test_subprocess_function_collects_and_calls_callback(
        self,
        mock_collect: MagicMock,
    ) -> None:
        """Test the subprocess entry point invokes the callback."""
        usage = ProcessGroupResourceUsage(
            pid=os.getpid(),
            pgid=os.getpgrp(),
            cpu_percent=50.0,
            rss_bytes=1048576,
            pss_bytes=800000,
            private_bytes=600000,
            disk_read_bytes=4096,
            disk_write_bytes=8192,
            num_procs=3,
            net_rx_bytes=100,
            net_tx_bytes=200,
        )
        mock_collect.return_value = (usage, 500000, 1000000, 100, 200)

        mock_callback = AsyncMock()

        call_count = 0
        original_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

        async def counting_sleep(delay: float) -> None:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise KeyboardInterrupt
            await original_sleep(0)

        with (
            patch("asyncio.sleep", counting_sleep),
            patch(f"{_MODULE}.signal.signal"),
        ):
            try:
                _pgrp_monitor_subprocess(0.01, mock_callback)
            except KeyboardInterrupt:
                pass

        mock_collect.assert_called()
        mock_callback.assert_called()
        received = mock_callback.call_args[0][0]
        self.assertIsInstance(received, ProcessGroupResourceUsage)
        self.assertEqual(received.cpu_percent, 50.0)
        self.assertEqual(received.rss_bytes, 1048576)
        self.assertEqual(received.pss_bytes, 800000)
        self.assertEqual(received.private_bytes, 600000)
        self.assertEqual(received.disk_read_bytes, 4096)
        self.assertEqual(received.disk_write_bytes, 8192)
        self.assertEqual(received.num_procs, 3)
        self.assertEqual(received.net_rx_bytes, 100)
        self.assertEqual(received.net_tx_bytes, 200)
