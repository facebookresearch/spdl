# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A process pool pickles the arguments its workers share once, not once per worker."""

import multiprocessing as mp
import os
import pickle
import tempfile
import threading
import unittest
from functools import partial
from multiprocessing import reduction, resource_sharer
from typing import Any

from parameterized import parameterized
from spdl.pipeline import PipelineBuilder
from spdl.pipeline._process_start import _pickle_shared_args, _unpickle_shared_args
from spdl.pipeline._subprocess_worker_pool import _WorkerPool
from spdl.pipeline.defs import MAIN_PROCESS, ProcessPoolExecutorConfig

# ``DupFd`` exists only where file descriptors can be sent (not on Windows).
_HAS_DUP_FD: bool = hasattr(reduction, "DupFd")
_NUM_WORKERS = 4
_TIMEOUT_S = 60

# Set by ``_init_worker`` in each worker.
_INIT_VALUE: int | None = None

# Workers start from several threads, and appends to one file can race on Windows.
_COUNT_LOCK = threading.Lock()


def _rebuild(path: str, value: int) -> "_Counted":
    return _Counted(path, value)


class _Counted:
    """Appends a line to ``path`` each time it is pickled.

    ``__reduce__`` runs in the parent, so the file counts the pickling of the
    worker arguments across all workers.
    """

    def __init__(self, path: str, value: int) -> None:
        self.path = path
        self.value = value

    def __reduce__(self) -> tuple[Any, tuple[str, int]]:
        with _COUNT_LOCK, open(self.path, "a") as f:
            f.write("x\n")
        return _rebuild, (self.path, self.value)


class _AddOffset:
    def __init__(self, offset: _Counted) -> None:
        self.offset = offset

    def __call__(self, x: int) -> int:
        return x + self.offset.value


def _init_worker(counted: _Counted, event: Any = None) -> None:
    global _INIT_VALUE
    _INIT_VALUE = counted.value
    if event is not None:
        event.set()


def _add_init_value(x: int) -> int:
    assert _INIT_VALUE is not None
    return x + _INIT_VALUE


def _count(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return len(f.readlines())


def _start_methods() -> list[tuple[str]]:
    return [
        (m,) for m in ("fork", "forkserver", "spawn") if m in mp.get_all_start_methods()
    ]


class RegionSharedArgsTest(unittest.TestCase):
    """The region config and initializer arguments of a process region."""

    def _run_region(self, mp_context: str, initargs: tuple[Any, ...]) -> list[int]:
        n = 16
        offset = _Counted(self.op_path, 100)
        pipeline = (
            PipelineBuilder()
            .add_source(range(n))
            .to(
                ProcessPoolExecutorConfig(
                    max_workers=_NUM_WORKERS,
                    mp_context=mp_context,
                    initializer=_init_worker,
                    initargs=initargs,
                )
            )
            .pipe(_AddOffset(offset), concurrency=2)
            .pipe(_add_init_value)
            .to(MAIN_PROCESS)
            .add_sink(n)
            .build(num_threads=4)
        )
        with pipeline.auto_stop():
            results = sorted(pipeline.get_iterator(timeout=_TIMEOUT_S))
        self.assertEqual(results, [x + 100 + 7 for x in range(n)])
        return results

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.op_path = os.path.join(tmp.name, "op")
        self.init_path = os.path.join(tmp.name, "init")

    @parameterized.expand(_start_methods())
    def test_shared_args_pickled_once(self, mp_context: str) -> None:
        """The config and initargs are pickled once for all workers (never with fork)."""
        self._run_region(mp_context, (_Counted(self.init_path, 7),))

        expected = 0 if mp_context == "fork" else 1
        self.assertEqual(_count(self.op_path), expected)
        self.assertEqual(_count(self.init_path), expected)

    @parameterized.expand([(m,) for (m,) in _start_methods() if m != "fork"])
    def test_spawn_only_initarg_falls_back(self, mp_context: str) -> None:
        """An initarg that pickles only while spawning makes each start pickle the
        shared arguments, as without the optimization."""
        event = mp.get_context(mp_context).Event()
        self._run_region(mp_context, (_Counted(self.init_path, 7), event))

        self.assertTrue(event.is_set())
        # The failed attempt pickles the objects before the event once more.
        self.assertEqual(_count(self.op_path), _NUM_WORKERS + 1)
        self.assertEqual(_count(self.init_path), _NUM_WORKERS + 1)


class WorkerPoolSharedArgsTest(unittest.TestCase):
    """The initializer arguments of a hoisted ``ProcessPoolExecutor``."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "init")

    def _run_pool(self, mp_context: str, initargs: tuple[Any, ...]) -> None:
        pool = _WorkerPool(
            mp.get_context(mp_context), _NUM_WORKERS, _init_worker, initargs
        )
        try:
            executor = pool.make_executor()
            futures = [executor.submit(_add_init_value, x) for x in range(16)]
            results = [f.result(timeout=_TIMEOUT_S) for f in futures]
            executor.shutdown()
        finally:
            pool.shutdown()
        self.assertEqual(results, [x + 7 for x in range(16)])

    @parameterized.expand(_start_methods())
    def test_initargs_pickled_once(self, mp_context: str) -> None:
        """The initargs are pickled once for all workers (never with fork)."""
        self._run_pool(mp_context, (_Counted(self.path, 7),))

        self.assertEqual(_count(self.path), 0 if mp_context == "fork" else 1)

    @parameterized.expand([(m,) for (m,) in _start_methods() if m != "fork"])
    def test_spawn_only_initarg_falls_back(self, mp_context: str) -> None:
        """An initarg that pickles only while spawning is passed per worker."""
        event = mp.get_context(mp_context).Event()
        self._run_pool(mp_context, (_Counted(self.path, 7), event))

        self.assertTrue(event.is_set())
        # The failed attempt pickles the objects before the event once more.
        self.assertEqual(_count(self.path), _NUM_WORKERS + 1)


def _method_owner() -> list[int]:
    return []


def _rebuild_fd(handle: Any) -> int:
    return handle.detach()


class _SharesFd:
    """Shares a file descriptor with the child it is pickled for, with ``DupFd``."""

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def __reduce__(self) -> tuple[Any, tuple[Any]]:
        return _rebuild_fd, (reduction.DupFd(self.fd),)


class PickleSharedArgsTest(unittest.TestCase):
    """Which arguments ``_pickle_shared_args`` pickles in advance."""

    def test_fork_is_not_pickled(self) -> None:
        args = (object(),)
        self.assertIs(_pickle_shared_args(args, "fork"), args)

    def test_context_free_reducers_are_pickled(self) -> None:
        """Partials and bound methods, which ``ForkingPickler`` also reduces, pickle."""
        args = (partial(int, base=2), _method_owner().append, {"a": 1})
        packed = _pickle_shared_args(args, "forkserver")
        self.assertIsInstance(packed, bytes)
        func, method, mapping = _unpickle_shared_args(packed)
        self.assertEqual(func("11"), 3)
        self.assertEqual(method.__name__, "append")
        self.assertEqual(mapping, {"a": 1})

    def test_spawn_dependent_objects_are_passed_through(self) -> None:
        """Objects that pickle differently, or only, while spawning are not pickled."""
        ctx = mp.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        self.addCleanup(reader.close)
        self.addCleanup(writer.close)
        objs: list[Any] = [reader, ctx.Event(), ctx.Queue(), ctx.Value("i", 0)]
        if _HAS_DUP_FD:
            objs.append(_SharesFd(0))
        for obj in objs:
            with self.subTest(type=type(obj).__name__):
                args = (1, obj)
                self.assertIs(_pickle_shared_args(args, "spawn"), args)
        # A plain pickle of the connection would succeed and be broken in a child.
        pickle.dumps(reader)

    @unittest.skipUnless(_HAS_DUP_FD, "DupFd is unavailable on this platform")
    def test_refused_fd_handle_is_released(self) -> None:
        """The duplicate file descriptor of a refused ``DupFd`` handle is closed."""
        cache = resource_sharer._resource_sharer._cache  # type: ignore[attr-defined]
        registered = len(cache)
        args = (_SharesFd(0),)
        self.assertIs(_pickle_shared_args(args, "spawn"), args)
        self.assertEqual(len(cache), registered)

    def test_unpicklable_is_passed_through(self) -> None:
        args = (lambda: None,)
        self.assertIs(_pickle_shared_args(args, "spawn"), args)
