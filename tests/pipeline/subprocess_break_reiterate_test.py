# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Regression tests for reusable subprocess iterable lifecycle."""

import functools
import gc
import multiprocessing as mp
import os
import signal
import threading
import time
import unittest
import warnings
import weakref
from collections.abc import Iterable, Iterator
from functools import partial
from multiprocessing.connection import Connection
from typing import cast
from unittest.mock import patch

from spdl.pipeline import iterate_in_subprocess
from spdl.pipeline._iter_utils._subprocess import _SubprocessIterable


def _ignore_fork_warning(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"This process \(pid=\d+\) is multi-threaded, use of "
                    r"fork\(\) may lead to deadlocks in the child"
                ),
                category=DeprecationWarning,
            )
            return fn(*args, **kwargs)

    return wrapper


def _ignore_fork_warning_in_class(cls):
    for name, member in list(vars(cls).items()):
        if name.startswith("test_") and callable(member):
            setattr(cls, name, _ignore_fork_warning(member))
    return cls


class SourceIterable:
    def __init__(self, n: int) -> None:
        self.n = n

    def __iter__(self) -> Iterator[int]:
        yield from range(self.n)


class StalledSourceIterable:
    def __iter__(self) -> Iterator[int]:
        yield 0
        time.sleep(60)
        yield 1


class SlowTeardownIterable:
    def __iter__(self) -> Iterator[int]:
        try:
            i = 0
            while True:
                yield i
                i += 1
        finally:
            time.sleep(5)


def _raise_while_building_source() -> Iterable[int]:
    raise RuntimeError("source setup failed")


_HELD_SUBPROCESS_ITERABLE: Iterable[int] | None = None


def _retain_subprocess_iterable_until_process_exit(ready: Connection) -> None:
    global _HELD_SUBPROCESS_ITERABLE
    if os.name == "posix":
        os.setsid()
    _HELD_SUBPROCESS_ITERABLE = iterate_in_subprocess(
        partial(SourceIterable, 1), timeout=10
    )
    ready.send(None)
    ready.close()


@_ignore_fork_warning_in_class
class TestSubprocessBreakAndReiterate(unittest.TestCase):
    def test_explicit_shutdown_reaps_process_and_releases_queues(self) -> None:
        """Successful dataloader close releases its process and queue SemLocks."""
        src = iterate_in_subprocess(
            partial(SourceIterable, 3), timeout=30, mp_context="spawn"
        )
        self.assertIsInstance(src, _SubprocessIterable)
        assert isinstance(src, _SubprocessIterable)
        interface = src._interface
        self.assertIsNotNone(interface)
        assert interface is not None
        process = interface.process
        cmd_q = interface.cmd_q
        data_q = interface.data_q
        self.assertIsNotNone(cmd_q)
        self.assertIsNotNone(data_q)
        cmd_ref = weakref.ref(cmd_q)
        data_ref = weakref.ref(data_q)

        self.assertEqual(list(src), [0, 1, 2])
        src._shutdown()

        self.assertFalse(process.is_alive())
        self.assertIsNone(interface.cmd_q)
        self.assertIsNone(interface.data_q)
        del cmd_q, data_q
        gc.collect()
        self.assertIsNone(cmd_ref())
        self.assertIsNone(data_ref())

    def test_failed_source_setup_reaps_process(self) -> None:
        """Initialization failure closes the dataloader before propagating."""
        before = {p.pid for p in mp.active_children()}
        with self.assertRaisesRegex(RuntimeError, "source setup failed"):
            iterate_in_subprocess(
                _raise_while_building_source,
                timeout=30,
                mp_context="spawn",
            )
        leaked = [
            p for p in mp.active_children() if p.pid not in before and p.is_alive()
        ]
        self.assertEqual(leaked, [])

    def test_finalizer_wakes_blocked_parent_queue_reader(self) -> None:
        """Finalizer must wake a parent reader blocked on a stalled subprocess."""
        src = cast(
            _SubprocessIterable[int],
            iterate_in_subprocess(
                StalledSourceIterable,
                timeout=30,
                mp_context="spawn",
            ),
        )
        iterator = iter(src)
        self.assertEqual(next(iterator), 0)

        result: list[object] = []

        def read_next() -> None:
            try:
                result.append(next(iterator))
            except StopIteration:
                result.append("stopped")

        reader = threading.Thread(target=read_next)
        reader.start()
        time.sleep(0.1)

        src._finalizer()
        reader.join(timeout=10)

        self.assertFalse(reader.is_alive())
        self.assertEqual(result, ["stopped"])

    def test_finalizer_stops_reader_before_short_queue_timeout(self) -> None:
        """Intentional teardown wins a race with the normal result timeout."""
        src = cast(
            _SubprocessIterable[int],
            iterate_in_subprocess(
                StalledSourceIterable,
                timeout=30,
                mp_context="spawn",
            ),
        )
        interface = src._interface
        self.assertIsNotNone(interface)
        assert interface is not None
        interface.timeout = 0.3
        iterator = iter(src)
        self.assertEqual(next(iterator), 0)

        result: list[object] = []

        def read_next() -> None:
            try:
                result.append(next(iterator))
            except StopIteration:
                result.append("stopped")

        reader = threading.Thread(target=read_next)
        reader.start()
        time.sleep(0.05)

        src._finalizer()
        reader.join(timeout=10)

        self.assertFalse(reader.is_alive())
        self.assertEqual(result, ["stopped"])

    def test_finalizer_during_iteration_entry_stops_reader(self) -> None:
        """Closing queues while entering iteration ends the pending read."""
        src = cast(
            _SubprocessIterable[int],
            iterate_in_subprocess(
                StalledSourceIterable,
                timeout=30,
                mp_context="spawn",
            ),
        )
        iterator = iter(src)
        entered = threading.Event()
        resume = threading.Event()
        result: list[object] = []

        from spdl.pipeline._iter_utils import _subprocess

        original_enter_iteration_mode = _subprocess._enter_iteration_mode

        def gated_enter_iteration_mode(*args, **kwargs) -> None:
            entered.set()
            if not resume.wait(timeout=10):
                raise RuntimeError("Timed out waiting to resume iteration entry.")
            original_enter_iteration_mode(*args, **kwargs)

        def read_next() -> None:
            try:
                result.append(next(iterator))
            except StopIteration:
                result.append("stopped")

        with patch.object(
            _subprocess,
            "_enter_iteration_mode",
            side_effect=gated_enter_iteration_mode,
        ):
            reader = threading.Thread(target=read_next)
            reader.start()
            try:
                self.assertTrue(entered.wait(timeout=10))
                src._finalizer()
            finally:
                resume.set()
                src._finalizer()
                reader.join(timeout=10)

        self.assertFalse(reader.is_alive())
        self.assertEqual(result, ["stopped"])

    def test_finalizer_closes_paused_iterator_without_waiting(self) -> None:
        """Finalizing a paused iterator makes its next read stop promptly."""
        src = cast(
            _SubprocessIterable[int],
            iterate_in_subprocess(
                StalledSourceIterable,
                timeout=30,
                mp_context="spawn",
            ),
        )
        iterator = iter(src)
        self.assertEqual(next(iterator), 0)

        start = time.monotonic()
        src._finalizer()
        self.assertLess(time.monotonic() - start, 10)

        with self.assertRaises(StopIteration):
            next(iterator)

    def test_finalizer_lets_aborted_worker_finish_slow_teardown(self) -> None:
        """A worker that consumed ABORT is not terminated during a slow teardown."""
        src = cast(
            _SubprocessIterable[int],
            iterate_in_subprocess(
                SlowTeardownIterable,
                timeout=30,
                mp_context="spawn",
            ),
        )
        interface = src._interface
        assert interface is not None
        for _ in src:
            break

        src._finalizer()

        self.assertEqual(interface.process.exitcode, 0)

    def test_retained_iterable_does_not_block_process_exit(self) -> None:
        """A retained subprocess iterable must not block interpreter shutdown."""
        ctx = mp.get_context("spawn")
        ready, sender = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_retain_subprocess_iterable_until_process_exit,
            args=(sender,),
        )
        process.start()
        sender.close()
        process_id = process.pid
        if process_id is None:
            self.fail("The spawned process has no process ID after start().")
        blocked_exit = False
        try:
            self.assertTrue(
                ready.poll(timeout=30),
                "The spawned process did not initialize its subprocess iterable.",
            )
            ready.recv()
            process.join(timeout=10)
            blocked_exit = process.is_alive()
        finally:
            ready.close()
            if process.is_alive():
                if os.name == "posix":
                    os.killpg(process_id, signal.SIGKILL)
                else:
                    process.kill()
                process.join(timeout=10)

        self.assertFalse(
            blocked_exit,
            "The process remained alive while retaining a subprocess iterable.",
        )
        self.assertEqual(process.exitcode, 0)

    def test_break_then_reiterate(self) -> None:
        """Breaking out of a subprocess iterable must not prevent re-iteration.

        This is a regression test for the BaseException widening in D101554675.
        When a consumer `break`s out of `for ... in iterable`, Python sends
        GeneratorExit into the generator. Prior to D101554675, only
        (Exception, KeyboardInterrupt) triggered _shutdown(). After D101554675,
        BaseException (which includes GeneratorExit) triggers _shutdown(),
        making subsequent iter() calls raise RuntimeError.
        """
        src = iterate_in_subprocess(partial(SourceIterable, 10), timeout=10)

        # First iteration: consume only 3 items, then break
        count = 0
        for _item in src:
            count += 1
            if count >= 3:
                break

        # Second iteration: must succeed (worker should still be alive)
        result = list(src)
        self.assertEqual(result, list(range(10)))

    def test_break_then_reiterate_multiple_times(self) -> None:
        """Multiple break-then-reiterate cycles must all succeed."""
        src = iterate_in_subprocess(partial(SourceIterable, 5), timeout=10)

        for cycle in range(3):
            # Break after 2 items
            count = 0
            for _item in src:
                count += 1
                if count >= 2:
                    break

            # Full iteration must still work
            result = list(src)
            self.assertEqual(result, list(range(5)), f"cycle {cycle}")

    def test_partial_iteration_via_zip(self) -> None:
        """Partial iteration via zip() (which breaks implicitly) must not kill worker."""
        src = iterate_in_subprocess(partial(SourceIterable, 100), timeout=10)

        # zip stops when the shorter iterable is exhausted, causing
        # GeneratorExit on the longer one.
        partial_result = list(zip(range(3), src, strict=False))
        self.assertEqual(partial_result, [(0, 0), (1, 1), (2, 2)])

        # Subsequent full iteration must work
        result = list(src)
        self.assertEqual(result, list(range(100)))
