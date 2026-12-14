# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Start a pool's worker processes concurrently.

With the ``spawn`` and ``forkserver`` start methods, ``Process.start()`` pickles the
process object and writes it into a pipe that the new child reads. The child first
re-imports the parent's ``__main__`` module, and only then reads the rest of the
pipe. When the pickled arguments (for example a pipeline region's config and the
datasets it holds) exceed the pipe's capacity, ``start()`` therefore blocks until the
child has finished importing, and a loop of ``start()`` calls makes the children
import one after another. Starting the processes from threads lets those waits
overlap, so every child imports at the same time, as it already does when the
arguments are small.

The arguments that every worker of a pool shares (for example the region config and the
initializer) are pickled once, by :py:func:`_pickle_shared_args`, instead of once per
``start()``. The workers unpickle them with :py:func:`_unpickle_shared_args`.
"""

from __future__ import annotations

__all__ = ["_pickle_shared_args", "_start_processes", "_unpickle_shared_args"]

import array
import copyreg
import functools
import io
import logging
import pickle
import types
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing import resource_sharer
from multiprocessing.managers import BaseProxy
from multiprocessing.reduction import ForkingPickler
from typing import Any, NoReturn

_LG: logging.Logger = logging.getLogger(__name__)

_MAX_CONCURRENT_STARTS = 32


def _start_processes(processes: Sequence[Any], start_method: str) -> None:
    """Start every process in ``processes``.

    With ``spawn`` and ``forkserver``, the processes are started concurrently, so their
    arguments are pickled from several threads at once. Every start is attempted and
    the first failure is raised after all of them have returned (the others are
    logged); a process whose start
    failed is left unstarted (``pid is None``), so the caller can reap exactly the
    started ones. With ``fork``, ``start()`` does not wait for the child, and the
    processes are started one after another as before.
    """
    if start_method == "fork" or len(processes) <= 1:
        for process in processes:
            process.start()
        return
    pool = ThreadPoolExecutor(
        min(len(processes), _MAX_CONCURRENT_STARTS),
        thread_name_prefix="spdl_process_start",
    )
    try:
        futures = [pool.submit(process.start) for process in processes]
        wait(futures)
    finally:
        # On an interrupt, start no more processes and let the in-flight starts
        # finish, so the caller sees which processes exist.
        pool.shutdown(wait=True, cancel_futures=True)
    errors = [error for future in futures if (error := future.exception()) is not None]
    for error in errors[1:]:
        _LG.error("Another worker process failed to start", exc_info=error)
    if errors:
        raise errors[0]


class _SpawnOnlyReduction(Exception):
    """An object pickles differently, or only, while a process is being spawned."""


def _refuse(obj: object) -> NoReturn:
    raise _SpawnOnlyReduction(type(obj).__qualname__)


# ``ForkingPickler`` reducers that produce the same value in any context. Every other type
# with a ``ForkingPickler`` reducer is refused by ``_SharedArgsPickler``.
_CONTEXT_FREE_TYPES: tuple[type, ...] = (
    types.MethodType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    functools.partial,
    array.array,
    type({}.keys()),
    type({}.values()),
    type({}.items()),
)


# Objects that pickle differently outside of spawning. A manager proxy omits its
# authentication key. ``multiprocessing.reduction.DupFd`` returns a single-use handle,
# which only one worker could claim.
_SPAWN_DEPENDENT_TYPES: tuple[type, ...] = tuple(
    cls
    for cls in (
        BaseProxy,
        getattr(resource_sharer, "DupFd", None),
        getattr(resource_sharer, "DupSocket", None),
    )
    if cls is not None
)


def _release_shared_handle(handle: object) -> None:
    """Close the duplicate file descriptor that a refused ``DupFd`` handle registered.

    No child can claim it, since the arguments are then passed as they are.
    """
    cache = getattr(getattr(resource_sharer, "_resource_sharer", None), "_cache", None)
    ident = getattr(handle, "_id", None)
    if not isinstance(cache, dict) or not isinstance(ident, tuple) or len(ident) != 2:
        return
    entry = cache.pop(ident[1], None)
    if entry is not None:
        entry[1]()


class _SharedArgsPickler(pickle.Pickler):
    """A standard pickler that refuses objects whose pickled form depends on spawning.

    ``multiprocessing`` pickles a process object with ``ForkingPickler``. Some of its
    extra reducers (for example for ``Connection`` and, once registered by PyTorch,
    tensors) share a resource with the one child being spawned. Out of that context, a
    standard pickle would copy such an object or produce a broken one, so it is refused,
    and the arguments are passed as they are. The objects in ``_SPAWN_DEPENDENT_TYPES``
    are refused too.
    """

    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        table = dict(copyreg.dispatch_table)
        extra: dict[type, Any] = getattr(ForkingPickler, "_extra_reducers", {})
        for cls, reduce in extra.items():
            context_free = cls in _CONTEXT_FREE_TYPES and reduce.__module__ in (
                "multiprocessing.reduction",
                "multiprocessing.managers",
            )
            table[cls] = reduce if context_free else _refuse
        self.dispatch_table = table

    def reducer_override(self, obj: object) -> Any:
        if isinstance(obj, _SPAWN_DEPENDENT_TYPES):
            if not isinstance(obj, BaseProxy):
                _release_shared_handle(obj)
            _refuse(obj)
        return NotImplemented


def _pickle_shared_args(
    args: tuple[Any, ...], start_method: str
) -> tuple[Any, ...] | bytes:
    """Pickle the arguments that every worker of a pool receives, once.

    With ``spawn`` and ``forkserver``, ``Process.start()`` pickles the process
    arguments for each worker. Passing these arguments as bytes pickles them once, so a
    side effect of their ``__reduce__`` runs once, and not concurrently from the
    threads of :py:func:`_start_processes`.

    Returns ``args`` unchanged with ``fork`` (which does not pickle), and when ``args``
    cannot be pickled out of spawning (for example, it holds a ``multiprocessing``
    synchronization object, whose pickling raises ``RuntimeError``). Then each start
    pickles them as before, and reports any error as before. The failed attempt has
    then already pickled the objects before the failing one once.
    """
    if start_method == "fork":
        return args
    buffer = io.BytesIO()
    try:
        _SharedArgsPickler(buffer).dump(args)
    except Exception as error:
        _LG.debug("Pickling the shared worker arguments for each worker: %r", error)
        return args
    return buffer.getvalue()


def _unpickle_shared_args(args: tuple[Any, ...] | bytes) -> tuple[Any, ...]:
    """Restore the arguments returned by :py:func:`_pickle_shared_args` in a worker."""
    if isinstance(args, bytes):
        # Written by the parent, like the rest of the process arguments.
        return ForkingPickler.loads(args)
    return args
