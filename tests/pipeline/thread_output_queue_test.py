# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import threading
import time
import unittest
from collections.abc import Iterator
from unittest.mock import patch

from spdl.pipeline import PipelineBuilder
from spdl.pipeline._components._common import StageInfo
from spdl.pipeline._components._thread_queue import ThreadOutputQueue


def _info() -> StageInfo:
    return StageInfo(pipeline_id=0, stage_id="0", stage_name="sink")


def _drain(output: ThreadOutputQueue) -> None:
    while True:
        try:
            output.get_nowait()
        except queue.Empty:
            return


class ThreadOutputQueueTest(unittest.IsolatedAsyncioTestCase):
    async def test_buffered_put_avoids_executor(self) -> None:
        """A buffered thread sink accepts an item without scheduling executor work."""
        output = ThreadOutputQueue(_info(), buffer_size=1)
        loop = asyncio.get_running_loop()
        with patch.object(
            loop, "run_in_executor", side_effect=AssertionError("executor used")
        ):
            await output.put("item")
        self.assertEqual(output._queue.get_nowait(), "item")

    async def test_unbounded_queue_preserves_executor_yield(self) -> None:
        """An unbounded sink keeps the existing yielding producer path."""
        output = ThreadOutputQueue(_info(), buffer_size=0)
        loop = asyncio.get_running_loop()
        with patch.object(
            loop, "run_in_executor", wraps=loop.run_in_executor
        ) as submit:
            await output.put(1)
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(output.get_nowait(), 1)

    async def test_full_queue_keeps_bounded_fallback(self) -> None:
        """A full sink keeps the existing executor-backed blocking put behavior."""
        output = ThreadOutputQueue(_info(), buffer_size=1)
        await output.put(1)
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        original = loop.run_in_executor

        def submit(executor, fn, *args):
            entered.set()
            return original(executor, fn, *args)

        with patch.object(loop, "run_in_executor", side_effect=submit):
            task = asyncio.create_task(output.put(2))
            await asyncio.wait_for(entered.wait(), 2)
            self.assertFalse(task.done())
            self.assertEqual(output._queue.get_nowait(), 1)
            await asyncio.wait_for(task, 2)
        self.assertEqual(output._queue.get_nowait(), 2)

    async def test_no_stats_keeps_plain_queue(self) -> None:
        """Disabling stats retains the original standard-library queue storage."""
        output = ThreadOutputQueue(_info(), buffer_size=1)
        self.assertIs(type(output._queue), queue.Queue)
        async with output.stage_hook():
            await output.put(1)
            self.assertEqual(output.get_nowait(), 1)

    async def test_cancelled_put_releases_executor(self) -> None:
        """Cancelling a put that waits for space also ends its executor call, so
        the executor does not wait until the queue is read."""
        output = ThreadOutputQueue(_info(), buffer_size=1)
        await output.put(1)
        loop = asyncio.get_running_loop()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown, wait=False)
        loop.set_default_executor(executor)
        # If the call still waits (the bug), free it after the test, so that the
        # shutdown of the event loop does not wait for it.
        self.addCleanup(_drain, output)
        task = asyncio.create_task(output.put(2))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        # The only worker is free again, although nobody read the queue.
        await asyncio.wait_for(loop.run_in_executor(None, lambda: None), 1)
        self.assertEqual(output._queue.qsize(), 1)


class StopWithFullSinkTest(unittest.TestCase):
    def test_stop_with_endless_source_and_full_sink(self) -> None:
        """A pipeline whose sink is full and whose source never ends stops at
        once, and its threads end."""
        done = threading.Event()
        self.addCleanup(done.set)

        def src(i: int = -1) -> Iterator[int]:
            while not done.is_set():
                yield (i := i + 1)

        # Threads of earlier tests, which can live as long as the process.
        before = set(threading.enumerate())
        pipeline = PipelineBuilder().add_source(src()).add_sink(10).build(num_threads=1)
        pipeline.start()
        # Nothing is read, so the sink becomes full.
        time.sleep(0.3)
        t0 = time.monotonic()
        pipeline.stop(timeout=10)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        alive = [t.name for t in set(threading.enumerate()) - before]
        self.assertEqual(alive, [])
