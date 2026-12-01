# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Locate the cgroup of a process and read its memory headroom (Linux only).

Shared by the pinned-arena budget check and ``SystemMonitor``. Supports the unified (v2)
hierarchy and the v1 ``cpu``, ``cpuacct`` and ``memory`` controllers. The cgroup directory is
found through ``/proc/<pid>/mountinfo``, so a cgroup filesystem mounted elsewhere than
``/sys/fs/cgroup``, or with a namespaced root, resolves correctly. When ``mountinfo`` lists no
matching mount, a v2 cgroup falls back to ``/sys/fs/cgroup``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

__all__ = [
    "_CgroupLocation",
    "_locate_cgroup",
    "_memory_headroom",
]

# Prefix for absolute paths; tests point it at a fake root.
_ROOT: str = ""

_V2_DEFAULT_MOUNT = "/sys/fs/cgroup"
_V1_CONTROLLERS = ("cpu", "cpuacct", "memory")


@dataclass(frozen=True)
class _CgroupLocation:
    """Where a process's cgroup lives."""

    version: int
    """1 or 2."""
    path: str
    """The cgroup path as listed in ``/proc/<pid>/cgroup``."""
    dirs: dict[str, str] = field(default_factory=dict)
    """Directory per controller (``"cpu"``, ``"cpuacct"``, ``"memory"``). With v2 all of them
    are the same directory."""


@dataclass(frozen=True)
class _Mount:
    root: str
    mount_point: str
    fstype: str
    super_options: tuple[str, ...]


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _parse_mountinfo(text: str) -> list[_Mount]:
    mounts = []
    for line in text.splitlines():
        pre, sep, post = line.partition(" - ")
        if not sep:
            continue
        a, b = pre.split(), post.split()
        if len(a) < 5 or len(b) < 3:
            continue
        mounts.append(_Mount(a[3], a[4], b[0], tuple(b[2].split(","))))
    return mounts


def _relative(path: str, root: str) -> str | None:
    if root == "/":
        return path
    if path == root or path.startswith(root + "/"):
        return path[len(root) :] or "/"
    return None


def _join(mount_point: str, rel: str) -> str:
    return _ROOT + os.path.join(mount_point, rel.lstrip("/"))


def _locate_v2(path: str, mounts: list[_Mount]) -> _CgroupLocation:
    for m in mounts:
        if m.fstype == "cgroup2" and (rel := _relative(path, m.root)) is not None:
            d = _join(m.mount_point, rel)
            break
    else:
        d = _join(_V2_DEFAULT_MOUNT, path)  # e.g. no mountinfo
    return _CgroupLocation(2, path, dict.fromkeys(_V1_CONTROLLERS, d))


def _locate_v1(
    entries: list[tuple[list[str], str]], mounts: list[_Mount]
) -> _CgroupLocation | None:
    dirs: dict[str, str] = {}
    path = None
    for controllers, cg_path in entries:
        for ctrl in _V1_CONTROLLERS:
            if ctrl not in controllers or ctrl in dirs:
                continue
            for m in mounts:
                if m.fstype != "cgroup" or ctrl not in m.super_options:
                    continue
                if (rel := _relative(cg_path, m.root)) is not None:
                    dirs[ctrl] = _join(m.mount_point, rel)
                    path = cg_path
                    break
    return None if path is None else _CgroupLocation(1, path, dirs)


def _locate_cgroup(
    proc_root: str | None = None, pid: str = "self"
) -> _CgroupLocation | None:
    """Locate the cgroup of a process. ``None`` if it cannot be determined.

    Args:
        proc_root: The procfs mount. Defaults to ``/proc``.
        pid: The process, ``"self"`` by default.
    """
    if proc_root is None:
        proc_root = _ROOT + "/proc"
    if (cgroup := _read(f"{proc_root}/{pid}/cgroup")) is None:
        return None
    mounts = _parse_mountinfo(_read(f"{proc_root}/{pid}/mountinfo") or "")
    entries = []
    for line in cgroup.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            entries.append((parts[1].split(",") if parts[1] else [], parts[2]))
    # On a hybrid host the controllers are on v1 and the unified hierarchy is empty.
    if (v1 := _locate_v1(entries, mounts)) is not None:
        return v1
    for controllers, path in entries:
        if not controllers:
            return _locate_v2(path, mounts)
    return None


def _int(text: str | None) -> int | None:
    try:
        return None if text is None else int(text.strip())
    except ValueError:
        return None  # e.g. ``max``


def _memory_headroom(location: _CgroupLocation | None) -> int | None:
    """Bytes the cgroup can still charge before its v2 ``memory.max`` (``None`` if unlimited
    or unknown)."""
    if location is None or location.version != 2:
        return None
    d = location.dirs["memory"]
    limit = _int(_read(f"{d}/memory.max"))
    if limit is None:
        return None
    current = _int(_read(f"{d}/memory.current"))
    return None if current is None else limit - current
