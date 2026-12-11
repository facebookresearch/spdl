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
"""

from __future__ import annotations

__all__ = ["_start_processes"]

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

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
