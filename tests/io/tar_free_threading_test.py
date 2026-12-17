# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import io
import tarfile
import threading
import unittest

import spdl.io

# Two threads trigger the race reliably: a lost update of the shared export
# count releases the buffer when the count drops below the two live views.
_NUM_THREADS = 2
_NUM_SLICES = 500_000
_NUM_ROUNDS = 10


def _create_tar(num_files: int) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for i in range(num_files):
            content = bytes([i]) * 64
            info = tarfile.TarInfo(name=f"{i:04d}.bin")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _slice_repeatedly(view: memoryview, barrier: threading.Barrier) -> None:
    barrier.wait()
    for _ in range(_NUM_SLICES):
        view[0:8]


def _slice_until_stopped(
    view: memoryview, started: threading.Event, stop: threading.Event
) -> None:
    started.set()
    while not stop.is_set():
        for _ in range(1000):
            view[0:8]


class IterTarfileFreeThreadingTest(unittest.TestCase):
    def test_views_of_different_files_in_threads(self) -> None:
        """Threads that use the views of different files do not release each other's view."""
        num_threads = _NUM_THREADS
        for _ in range(_NUM_ROUNDS):
            data = _create_tar(num_threads)
            views = [view for _, view in spdl.io.iter_tarfile(data)]
            barrier = threading.Barrier(num_threads)

            threads = [
                threading.Thread(target=_slice_repeatedly, args=(v, barrier))
                for v in views
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for i, view in enumerate(views):
                self.assertEqual(bytes(view), bytes([i]) * 64)

    def test_views_used_while_iterating(self) -> None:
        """Threads that slice each view as soon as it is yielded do not release it."""
        num_files = 16
        for _ in range(_NUM_ROUNDS):
            stop = threading.Event()
            views, threads = [], []
            for _, view in spdl.io.iter_tarfile(_create_tar(num_files)):
                started = threading.Event()
                t = threading.Thread(
                    target=_slice_until_stopped, args=(view, started, stop)
                )
                t.start()
                started.wait()
                views.append(view)
                threads.append(t)
            stop.set()
            for t in threads:
                t.join()
            for i, view in enumerate(views):
                self.assertEqual(bytes(view), bytes([i]) * 64)
