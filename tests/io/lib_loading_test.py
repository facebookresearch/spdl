# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
import multiprocessing
import sys
import threading
import time
import unittest
from collections import Counter
from types import ModuleType

from spdl.io.lib import _load_once

from ..fixture import FFMPEG_CLI, get_sample


def _first_demux_from_threads(
    path: str,
    num_threads: int,
    queue: "multiprocessing.Queue[tuple[list[str], list[int], list[str], list[str]]]",
) -> None:
    # Runs in a new process, so the extension is not loaded yet.
    import spdl.io

    messages: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    logger = logging.getLogger("spdl.io.lib")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(_Handler())

    # The extensions imported before the threads start (none, if no import-time
    # code loads them).
    before = sorted(m for m in sys.modules if m.startswith("spdl.io.lib._spdl_ffmpeg"))
    barrier = threading.Barrier(num_threads)
    errors: list[str] = []
    num_packets = [0] * num_threads

    def run(i: int) -> None:
        barrier.wait()
        try:
            num_packets[i] = len(spdl.io.demux_video(path))
        except Exception as e:
            errors.append(repr(e))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    imports = [m for m in messages if m.startswith("Importing ")]
    queue.put((errors, num_packets, imports, before))


class TestLoadOnce(unittest.TestCase):
    def test_concurrent_first_calls_load_once(self) -> None:
        """Threads that call before the first load completes share that load."""
        calls = []
        module = ModuleType("m")

        @_load_once
        def load() -> ModuleType:
            calls.append(1)
            time.sleep(0.2)
            return module

        barrier = threading.Barrier(16)
        results: list[ModuleType] = []

        def run() -> None:
            barrier.wait()
            results.append(load())

        threads = [threading.Thread(target=run) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(calls), 1)
        self.assertEqual(results, [module] * 16)
        self.assertIs(load(), module)
        self.assertEqual(len(calls), 1)

    def test_failed_load_raises_on_every_call(self) -> None:
        """A failed load is not cached: each call loads again and raises."""
        calls = []

        @_load_once
        def load() -> ModuleType:
            calls.append(1)
            raise RuntimeError("Failed to import.")

        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "Failed to import."):
                load()
        self.assertEqual(len(calls), 2)


class TestFirstDemuxFromThreads(unittest.TestCase):
    def test_first_demux_from_many_threads(self) -> None:
        """The first demux calls of a process, made from 16 threads at once,
        all succeed and load the FFmpeg extension once."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -t 1 sample.mp4"
        )
        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[
            tuple[list[str], list[int], list[str], list[str]]
        ] = ctx.Queue()
        proc = ctx.Process(
            target=_first_demux_from_threads, args=(sample.path, 16, queue)
        )
        proc.start()
        errors, num_packets, imports, before = queue.get(timeout=120)
        proc.join(timeout=60)

        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(errors, [])
        self.assertEqual(before, [])
        self.assertEqual(set(num_packets), {25})
        self.assertGreater(len(imports), 0)
        self.assertEqual(max(Counter(imports).values()), 1)
