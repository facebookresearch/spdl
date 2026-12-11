# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import multiprocessing as mp
import pickle
import time
import unittest
from typing import Any

from spdl.pipeline._process_start import _start_processes

_DELAY_S = 1.0
_NUM_PROCESSES = 4


def _noop(*_args: Any) -> None:
    pass


def _rebuild_slowly(delay: float) -> "_SlowToUnpickle":
    time.sleep(delay)
    return _SlowToUnpickle(delay)


class _SlowToUnpickle:
    """Takes ``delay`` seconds to unpickle in the child, as a child that is
    still importing modules takes before it reads the rest of its arguments."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    def __reduce__(self) -> tuple[Any, tuple[float]]:
        return _rebuild_slowly, (self.delay,)


class _Unpicklable:
    def __reduce__(self) -> Any:
        raise pickle.PicklingError("not picklable")


@unittest.skipUnless(
    "forkserver" in mp.get_all_start_methods(),
    "forkserver start method is unavailable on this platform",
)
class StartProcessesTest(unittest.TestCase):
    def _join(self, processes: list[Any]) -> list[int | None]:
        for process in processes:
            if process.pid is not None:
                process.join(60)
        return [process.exitcode for process in processes]

    def _start(self, count: int) -> tuple[float, list[int | None]]:
        ctx = mp.get_context("forkserver")
        # Written after the slow object, and far larger than a pipe's capacity,
        # so a start returns only once the child has unpickled the slow object.
        payload = b"x" * (4 << 20)
        processes = [
            ctx.Process(target=_noop, args=(_SlowToUnpickle(_DELAY_S), payload))
            for _ in range(count)
        ]
        start = time.monotonic()
        _start_processes(processes, "forkserver")
        elapsed = time.monotonic() - start
        return elapsed, self._join(processes)

    def test_children_with_large_arguments_start_together(self) -> None:
        """Arguments larger than a pipe's capacity do not make each start wait
        for the previous child to read them."""
        one, exitcodes = self._start(1)
        self.assertEqual([0], exitcodes)
        # A start waits for the child's imports and the slow unpickling.
        self.assertGreaterEqual(one, _DELAY_S)

        several, exitcodes = self._start(_NUM_PROCESSES)

        self.assertEqual([0] * _NUM_PROCESSES, exitcodes)
        # One after another, the starts would take about _NUM_PROCESSES * one.
        self.assertLess(several, 2 * one)

    def test_failed_start_is_raised_after_the_others_start(self) -> None:
        """The first failed start is raised once every start has returned, the
        other failures are logged, and only the failed processes stay unstarted."""
        ctx = mp.get_context("forkserver")
        processes = [
            ctx.Process(target=_noop),
            ctx.Process(target=_noop, args=(_Unpicklable(),)),
            ctx.Process(target=_noop),
            ctx.Process(target=_noop, args=(_Unpicklable(),)),
        ]

        with (
            self.assertLogs("spdl.pipeline._process_start", "ERROR") as logs,
            self.assertRaises(pickle.PicklingError),
        ):
            _start_processes(processes, "forkserver")

        self.assertEqual(
            [True, False, True, False],
            [process.pid is not None for process in processes],
        )
        self.assertEqual([0, None, 0, None], self._join(processes))
        # The second failure is logged rather than lost.
        self.assertEqual(1, len(logs.records))
