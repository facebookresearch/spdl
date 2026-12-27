# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The drain of region queues at a stop through the connection of the queue, which
Windows uses. On other systems, the tests make the region use it too."""

import multiprocessing as mp
import time
import unittest
from multiprocessing.connection import Connection
from unittest import mock

from spdl.pipeline import _subprocess_pipeline_pool
from spdl.pipeline._subprocess_pipeline_pool import (
    _MessageDiscard,
    _POOL_SHUTDOWN,
    _ProcessBackend,
    _QueueDiscard,
)

# Modules, not their classes, so that this module does not run their tests again.
from . import marked_region_fuse_test, region_arena_stop_test


def _full_queue(ctx: object, n: int) -> object:
    q = ctx.Queue(n)  # type: ignore[attr-defined]
    for i in range(n):
        q.put(i)
    # Wait until the feeder thread has written every item to the pipe.
    deadline = time.monotonic() + 10
    while q._reader.poll(0) is False and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)
    return q


def _close(q: object) -> None:
    q.close()  # type: ignore[attr-defined]
    q.join_thread()  # type: ignore[attr-defined]


class MessageDiscardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = mp.get_context("spawn")

    def test_drops_whole_messages_and_frees_their_places(self) -> None:
        """Every message read is dropped, and the queue has room for as many new ones."""
        q = _full_queue(self.ctx, 3)
        try:
            discard = _MessageDiscard(q, q._reader)  # type: ignore[attr-defined]
            self.assertTrue(discard.run(lambda: False, 1.0, until_idle=True))
            for i in range(3):
                q.put_nowait(10 + i)  # type: ignore[attr-defined]
            self.assertEqual(q.get(timeout=5), 10)  # type: ignore[attr-defined]
        finally:
            _close(q)

    def test_stops_between_messages(self) -> None:
        """A stop request ends the reads after the current message."""
        q = _full_queue(self.ctx, 3)
        try:
            discard = _MessageDiscard(q, q._reader)  # type: ignore[attr-defined]
            requests = iter([False])
            self.assertTrue(
                discard.run(lambda: next(requests, True), 1.0, until_idle=False)
            )
            self.assertEqual(q.get(timeout=5), 1)  # type: ignore[attr-defined]
        finally:
            _close(q)

    def test_the_message_path_is_chosen_without_raw_pipe_reads(self) -> None:
        """Raw reads where the pipe allows them, else (and on Windows) whole messages."""
        q = self.ctx.Queue(1)
        try:
            # A Windows queue uses a `PipeConnection`, whose pipe is not read raw.
            raw = isinstance(q._reader, Connection)  # type: ignore[attr-defined]
            with mock.patch.object(
                _subprocess_pipeline_pool, "_RAW_PIPE_DISCARD", True
            ):
                expected = _QueueDiscard if raw else _MessageDiscard
                self.assertIs(type(_QueueDiscard.of(q)), expected)
            with mock.patch.object(
                _subprocess_pipeline_pool, "_RAW_PIPE_DISCARD", False
            ):
                self.assertIs(type(_QueueDiscard.of(q)), _MessageDiscard)
        finally:
            _close(q)


@mock.patch.object(_subprocess_pipeline_pool, "_RAW_PIPE_DISCARD", False)
class RegionStopWithoutRawPipeReadsTest(unittest.TestCase):
    """The region stop tests with the drain that Windows uses."""

    def test_shutdown_marker_reaches_a_full_input_queue(self) -> None:
        q = _full_queue(mp.get_context("spawn"), 2)
        try:
            _ProcessBackend(mp.get_context("spawn")).try_put_shutdown(q)
            self.assertEqual(q.get(timeout=5), (_POOL_SHUTDOWN, None))  # type: ignore[attr-defined]
        finally:
            _close(q)

    def test_early_stop_lets_workers_blocked_on_output_exit(self) -> None:
        name = "test_early_stop_lets_workers_blocked_on_output_exit"
        getattr(marked_region_fuse_test.RegionBehaviorTest(name), name)()

    def test_stop_wakes_ring_workers_waiting_for_arena_space(self) -> None:
        name = "test_stop_wakes_workers_waiting_for_arena_space_1_ring"
        getattr(region_arena_stop_test.RegionArenaStopTest(name), name)()

    def test_stop_wakes_pool_workers_waiting_for_arena_space(self) -> None:
        name = "test_stop_wakes_workers_waiting_for_arena_space_0_pool"
        getattr(region_arena_stop_test.RegionArenaStopTest(name), name)()
