# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import gc
import sys
import time
import unittest
from typing import Any

import numpy as np
from parameterized import parameterized
from spdl.pipeline import (
    PipelineBuilder,
    SharedMemoryRingBuffer,
    SharedMemorySegmentPool,
)
from spdl.pipeline._subprocess_pipeline_pool import (
    _ProcessWorker,
    _SubprocessPipelinePool,
)
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

_TIMEOUT = 60
_NUM_WORKERS = 2


def _payload(index: int) -> dict[str, Any]:
    return {"id": index, "data": np.full(1 << 16, index % 251, dtype=np.uint8)}


def _arenas(kind: str) -> list[Any]:
    # A long acquire timeout, so that only the stop can wake a waiting worker.
    if kind == "pool":
        return [
            SharedMemorySegmentPool(1 << 20, 2, acquire_timeout=_TIMEOUT)
            for _ in range(_NUM_WORKERS)
        ]
    return [
        SharedMemoryRingBuffer(1 << 18, acquire_timeout=_TIMEOUT)
        for _ in range(_NUM_WORKERS)
    ]


def _build(arenas: list[Any], n: int) -> Any:
    return (
        PipelineBuilder()
        .add_source(range(n))
        .to(ProcessPoolExecutorConfig(max_workers=_NUM_WORKERS, mp_context="spawn"))
        .pipe(_payload)
        .to(MAIN_PROCESS, arena=arenas)
        .add_sink(1)
        .build(num_threads=2)
    )


class RegionArenaStopTest(unittest.TestCase):
    @parameterized.expand([("pool",), ("ring",)])
    def test_stop_wakes_workers_waiting_for_arena_space(self, kind: str) -> None:
        """Catches a stop that terminates region workers that wait for arena space.

        The consumer holds the items it reads, and the unread items fill the rest of
        each arena, so every worker waits for space. The stop must wake them, so that
        they exit with code 0 without an error log.
        """
        if kind == "ring" and sys.platform == "win32":
            # A ring frees its space when the main process reads a unit, so the output
            # queue of the region fills first, and the workers wait on that queue, not
            # on the ring. Only on POSIX does a stop drain that queue (it needs pipe
            # queues), so that the workers go on until the ring is full.
            self.skipTest("Draining the region output queue at a stop needs POSIX")
        arenas = _arenas(kind)
        try:
            pipeline = _build(arenas, 10_000)
            (pool,) = pipeline._impl._pools
            assert isinstance(pool, _SubprocessPipelinePool)
            procs = []
            for worker in pool._workers:
                assert isinstance(worker, _ProcessWorker)
                procs.append(worker._proc)
            held = []
            with self.assertNoLogs("spdl", level="ERROR"):
                with pipeline.auto_stop():
                    for item in pipeline.get_iterator(timeout=_TIMEOUT):
                        held.append(item)
                        if len(held) == 2:
                            break
                    # Let the workers fill the arenas and wait for space.
                    time.sleep(2)
                    t0 = time.monotonic()
            elapsed = time.monotonic() - t0
            self.assertEqual([proc.exitcode for proc in procs], [0] * _NUM_WORKERS)
            # Without the wake-up, each worker waits out a 3 s join and is terminated.
            self.assertLess(elapsed, 3)
            del held, item, pipeline, pool
            gc.collect()
        finally:
            for arena in arenas:
                arena.close()
                arena.close()
                with contextlib.suppress(BufferError):
                    # The stopped pipeline did not read the last units. They are
                    # retired when this process exits.
                    arena.unlink()

    @parameterized.expand([("pool",), ("ring",)])
    def test_interrupt_is_cleared_only_by_the_next_region(self, kind: str) -> None:
        """Catches a region interrupt that is terminal, which makes the arena unusable
        for a later region, or one that a late writer of the stopping region clears,
        which lets that writer wait for space again."""
        arena = _arenas(kind)[0]
        try:
            arena._interrupt_region()
            writer = arena.open_writer()
            self.assertTrue(arena._region_stopped)
            arena._resume_region()
            self.assertFalse(arena._region_stopped)
            writer.begin_unit()
            writer.write_binary(b"x" * 16)
            writer.commit_unit()
        finally:
            arena.close()
            arena.unlink()
