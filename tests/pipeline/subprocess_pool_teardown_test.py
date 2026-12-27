# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The teardown of the worker pools of a pipeline in a subprocess, when the
cyclic garbage collector collects its iterable."""

import concurrent.futures.thread as futures_thread
import gc
import os
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from spdl.pipeline import _subprocess_worker_pool
from spdl.pipeline._subprocess_worker_pool import _IterableWithPoolShutdown


class _Pool:
    """A pool whose shutdown uses an executor, as the worker pools do."""

    def __init__(self) -> None:
        self.shut_down = threading.Event()

    def shutdown(self) -> None:
        with ThreadPoolExecutor(1) as executor:
            executor.submit(lambda: None).result()
        self.shut_down.set()


class PoolTeardownTest(unittest.TestCase):
    def test_collected_by_the_gc_while_an_executor_lock_is_held(self) -> None:
        """When the GC collects the iterable while the thread holds the lock that
        `ThreadPoolExecutor.submit` holds, the collection does not wait for the
        teardown, and the teardown is done after the lock is released."""
        lock = getattr(futures_thread, "_global_shutdown_lock", None)
        if lock is None:
            self.skipTest("This Python has no global lock in `ThreadPoolExecutor`.")
        # A queue and a thread for the teardowns of this test only. The thread of the
        # process does the teardowns one after another, so the teardowns of pipelines
        # of earlier tests, which the GC can have scheduled, could delay this one.
        deferred = mock.patch.object(_subprocess_worker_pool, "_DEFERRED", None)
        deferred.start()
        self.addCleanup(deferred.stop)
        pool = _Pool()
        wrapper = _IterableWithPoolShutdown([], [pool])
        # Only the cyclic GC can collect it.
        wrapper.cycle = wrapper  # type: ignore[attr-defined]
        ref = weakref.ref(wrapper)
        del wrapper

        collected = threading.Event()

        def collect() -> None:
            gc.collect()
            collected.set()

        # An automatic collection in this thread would run the finalizer here.
        gc.disable()
        try:
            with lock:
                threading.Thread(target=collect, daemon=True).start()
                self.assertTrue(collected.wait(2))
                self.assertIsNone(ref(), "The GC did not collect the iterable.")
                self.assertFalse(pool.shut_down.is_set())
        finally:
            gc.enable()
        self.assertTrue(pool.shut_down.wait(10))

    def test_released_without_the_gc(self) -> None:
        """When the last reference goes, or the finalizer is called, the teardown
        is done at once, as before."""
        pool = _Pool()
        wrapper = _IterableWithPoolShutdown([], [pool])
        del wrapper
        self.assertTrue(pool.shut_down.is_set())

        pool = _Pool()
        wrapper = _IterableWithPoolShutdown([], [pool])
        wrapper._finalizer()
        self.assertTrue(pool.shut_down.is_set())

    def test_without_fork(self) -> None:
        """Where `os.register_at_fork` does not exist (Windows), the first wrapper
        of a process still sets up the teardown, and the teardown works."""
        # On Windows, it does not exist already.
        register_at_fork = getattr(os, "register_at_fork", None)
        if register_at_fork is not None:
            del os.register_at_fork
        try:
            # As in a new process: nothing is set up yet.
            with (
                mock.patch.object(_subprocess_worker_pool, "_DEFERRED", None),
                mock.patch.object(_subprocess_worker_pool.gc, "callbacks", []),
            ):
                pool = _Pool()
                wrapper = _IterableWithPoolShutdown([], [pool])
                wrapper._finalizer()
                self.assertTrue(pool.shut_down.is_set())
        finally:
            if register_at_fork is not None:
                os.register_at_fork = register_at_fork
