# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared-memory creation, stale-segment cleanup and non-owning attachments."""

from __future__ import annotations

import errno
import inspect
import mmap
import os
import secrets
import sys
from collections.abc import Callable
from multiprocessing import shared_memory
from types import ModuleType
from typing import cast

from ._sync import _process_exists

__all__ = ["_attach", "_check_space", "_create"]

_SHM_DIR = "/dev/shm"
_PREFIX = "spdl"
# The process that last ran the sweep. A forked child sweeps again.
_swept_pid = 0


def _namespace() -> str:
    """Return the pid namespace id, so the sweep only judges pids it can see."""
    try:
        return "".join(filter(str.isdigit, os.readlink("/proc/self/ns/pid"))) or "0"
    except OSError:
        return "0"


def _start_time(pid: int | str = "self") -> int:
    """Return the start time in clock ticks after boot, or 0 when unknown.

    With the pid, it identifies a process even when the pid is reused.
    """
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rpartition(")")[2].split()[19])
    except (OSError, ValueError, IndexError):
        return 0


def _scan() -> list[tuple[str, os.stat_result, bool]]:
    """List SPDL segments of this pid namespace as ``(name, stat, stale)``."""
    namespace = _namespace()
    found = []
    for name in os.listdir(_SHM_DIR):
        parts = name.split("_")
        if len(parts) != 5 or parts[:2] != [_PREFIX, namespace]:
            continue
        if not (parts[2].isdigit() and parts[3].isdigit()):
            continue
        try:
            stat = os.stat(os.path.join(_SHM_DIR, name))
        except OSError:
            continue
        pid, start = int(parts[2]), int(parts[3])
        reused = start != 0 and _start_time(pid) not in (0, start)
        found.append((name, stat, reused or not _process_exists(pid)))
    return found


def _sweep(force: bool = False) -> None:
    """Remove this user's SPDL segments whose creator exited.

    Without ``force``, it runs once per process.
    """
    global _swept_pid
    if _swept_pid == os.getpid() and not force:
        return
    _swept_pid = os.getpid()
    for name, stat, stale in _scan():
        if stale and stat.st_uid == os.getuid():
            try:
                os.unlink(os.path.join(_SHM_DIR, name))
            except OSError:
                pass


def _no_space(requested: int) -> OSError:
    """Describe a full shared-memory directory: a leak or an undersized one."""
    stats = os.statvfs(_SHM_DIR)
    mib = 2**20
    live, dead = [], []
    for _, stat, stale in _scan():
        (dead if stale else live).append(stat.st_blocks * 512)
    return OSError(
        errno.ENOSPC,
        f"{_SHM_DIR} cannot hold a new {requested / mib:.1f} MiB SPDL arena: "
        f"{stats.f_bavail * stats.f_frsize / mib:.1f} MiB free of "
        f"{stats.f_blocks * stats.f_frsize / mib:.1f} MiB. "
        f"It holds {len(live)} SPDL segments of running processes "
        f"({sum(live) / mib:.1f} MiB) and {len(dead)} of exited processes "
        f"({sum(dead) / mib:.1f} MiB). Segments of exited processes are leaks; "
        "SPDL removes only those of the current user. Otherwise, make "
        f"{_SHM_DIR} larger (for example `docker run --shm-size`) or the "
        "arena smaller.",
    )


def _check_space(nbytes: int) -> None:
    """Remove stale SPDL segments, then check that ``nbytes`` fit.

    Raises:
        OSError: ``ENOSPC``, with the space and segment counts, when the
            shared-memory directory has less than ``nbytes`` free. Linux
            delivers ``SIGBUS`` instead when a write finds it full later.
    """
    if not os.path.isdir(_SHM_DIR):
        return
    # When space is short, sweep again: segments can leak after the first sweep.
    for force in (False, True):
        _sweep(force)
        stats = os.statvfs(_SHM_DIR)
        if nbytes <= stats.f_bavail * stats.f_frsize:
            return
    raise _no_space(nbytes)


def _create(size: int) -> shared_memory.SharedMemory:
    """Create an owning segment named ``spdl_<ns>_<pid>_<start>_<random>``.

    ``<ns>`` is the pid namespace id and ``<start>`` the creator's start time.
    macOS has neither (both are 0), so the name stays within its 31-character
    limit there.
    """
    prefix = f"{_PREFIX}_{_namespace()}_{os.getpid()}_{_start_time()}"
    while True:
        name = f"{prefix}_{secrets.token_hex(4)}"
        try:
            return shared_memory.SharedMemory(name=name, create=True, size=size)
        except FileExistsError:
            continue
        except OSError as error:
            if error.errno == errno.ENOSPC and os.path.isdir(_SHM_DIR):
                raise _no_space(size) from error
            raise


class _AttachedSharedMemory(shared_memory.SharedMemory):
    """Protect the stdlib's constructor error cleanup from unlinking an owner."""

    def __init__(self, name: str) -> None:
        self._initializing = True
        try:
            initialize = cast(Callable[..., None], super().__init__)
            initialize(name=name, track=False)
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:  # noqa: B036 - Primary error wins.
                error.add_note(
                    f"Non-owning attachment cleanup failed: {cleanup_error!r}"
                )
            raise
        finally:
            self._initializing = False

    def unlink(self) -> None:
        if not self._initializing:
            raise RuntimeError(
                "Non-owning shared-memory attachments must not unlink names"
            )

    def __reduce__(
        self,
    ) -> tuple[Callable[[str], shared_memory.SharedMemory], tuple[str]]:
        return _attach, (self.name,)


class _UntrackedSharedMemory(shared_memory.SharedMemory):
    """CPython POSIX fallback for versions without the track keyword."""

    def __init__(self, name: str) -> None:
        self._name = "/" + name.lstrip("/")
        self._fd = -1
        self._mmap: mmap.mmap | None = None
        self._buf: memoryview | None = None
        self._track = False
        try:
            posix = cast(ModuleType, shared_memory)._posixshmem
            self._fd = posix.shm_open(self._name, os.O_RDWR, mode=0o600)
            self._size = os.fstat(self._fd).st_size
            self._mmap = mmap.mmap(self._fd, self._size)
            self._buf = memoryview(self._mmap)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(
                    f"Non-owning attachment cleanup failed: {cleanup_error!r}"
                )
            raise

    def unlink(self) -> None:
        raise RuntimeError("Non-owning shared-memory attachments must not unlink names")


def _attach(name: str) -> shared_memory.SharedMemory:
    """Attach without registering or unregistering the owner's shared name.

    Related multiprocessing processes share a tracker *set*, not per-handle
    refcounts. Register-then-unregister in a consumer can remove the owner's
    entry or race a second unregister. Use the stdlib's track=False capability
    when present (including backports); older CPython POSIX runtimes attach
    directly with shm_open/mmap. No process-global tracker monkeypatch is used.

    Args:
        name: Existing shared-memory name.

    Returns:
        A non-owning mapping. Only the arena owner removes the shared name.
    """
    if sys.platform == "win32":
        return shared_memory.SharedMemory(name=name)
    if "track" in inspect.signature(shared_memory.SharedMemory).parameters:
        return _AttachedSharedMemory(name)
    return _UntrackedSharedMemory(name)
