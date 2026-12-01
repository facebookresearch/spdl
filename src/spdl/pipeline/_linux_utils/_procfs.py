# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Read process, thread and cgroup counters from Linux ``/proc`` and cgroupfs.

The formats are defined by the kernel, so the readers are written against the kernel's
guarantees rather than a particular distribution:

- ``stat``: ``comm`` may contain spaces and parentheses, so fields are parsed after the
  last ``)``. Fields are only ever appended, so extra trailing fields are ignored.
- ``status``, ``io``, ``smaps_rollup``, ``cpu.stat``, ``memory.stat``: parsed by key. Any
  key or file may be missing: ``smaps_rollup`` needs Linux 4.14, ``RssAnon`` 4.5, ``io``
  needs task I/O accounting and ptrace-level access.
- ``task/<tid>/children`` needs ``CONFIG_PROC_CHILDREN``; without it the family is found
  from the ppid of every process.
- cgroup v1 and v2 differ in layout. PSI needs v2 (or ``/proc/pressure``) and
  ``CONFIG_PSI``, and can be disabled at boot.
- A process or thread can exit at any point; that is normal and only drops its record.

Unavailable values are ``-1`` in the raw records and ``None`` once converted, never ``0``.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType

from ._cgroup import _locate_cgroup

__all__ = [
    "_CgroupReader",
    "_FamilyTracker",
    "_load_native",
    "_PROC_FIELDS",
    "_RawSample",
    "_parse_pressure",
    "_Reader",
    "_THREAD_FIELDS",
]

_LG: logging.Logger = logging.getLogger(__name__)

_MISSING = -1

# Keep in sync with spdl/io/lib/procfs/register.cpp.
_PROC_FIELDS: tuple[str, ...] = (
    "pid",
    "ppid",
    "pgid",
    "starttime",
    "minflt",
    "cminflt",
    "majflt",
    "cmajflt",
    "utime",
    "stime",
    "cutime",
    "cstime",
    "num_threads",
    "rss_pages",
    "vm_rss_kb",
    "rss_anon_kb",
    "rss_file_kb",
    "rss_shmem_kb",
    "vm_hwm_kb",
    "vm_swap_kb",
    "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches",
    "rchar",
    "wchar",
    "syscr",
    "syscw",
    "read_bytes",
    "write_bytes",
    "cancelled_write_bytes",
    "pss_kb",
    "pss_anon_kb",
    "anonymous_kb",
    "swap_kb",
    "private_clean_kb",
    "private_dirty_kb",
)

_THREAD_FIELDS: tuple[str, ...] = (
    "pid",
    "tid",
    "minflt",
    "majflt",
    "utime",
    "stime",
    "processor",
    "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches",
    "run_ns",
    "wait_ns",
    "timeslices",
    "starttime",
)

_P = {name: i for i, name in enumerate(_PROC_FIELDS)}
_T = {name: i for i, name in enumerate(_THREAD_FIELDS)}

# 1-based ``stat`` field numbers (see proc(5)) of the values read.
_STAT_FIELDS: dict[str, int] = {
    "ppid": 4,
    "pgid": 5,
    "minflt": 10,
    "cminflt": 11,
    "majflt": 12,
    "cmajflt": 13,
    "utime": 14,
    "stime": 15,
    "cutime": 16,
    "cstime": 17,
    "num_threads": 20,
    "starttime": 22,
    "rss_pages": 24,
    "processor": 39,
}

_PROC_STATUS_KEYS: dict[str, str] = {
    "VmRSS": "vm_rss_kb",
    "RssAnon": "rss_anon_kb",
    "RssFile": "rss_file_kb",
    "RssShmem": "rss_shmem_kb",
    "VmHWM": "vm_hwm_kb",
    "VmSwap": "vm_swap_kb",
    "voluntary_ctxt_switches": "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches": "nonvoluntary_ctxt_switches",
}
_IO_KEYS: dict[str, str] = {
    k: k
    for k in (
        "rchar",
        "wchar",
        "syscr",
        "syscw",
        "read_bytes",
        "write_bytes",
        "cancelled_write_bytes",
    )
}
_SMAPS_KEYS: dict[str, str] = {
    "Pss": "pss_kb",
    "Pss_Anon": "pss_anon_kb",
    "Anonymous": "anonymous_kb",
    "Swap": "swap_kb",
    "Private_Clean": "private_clean_kb",
    "Private_Dirty": "private_dirty_kb",
}
_THREAD_STATUS_KEYS: dict[str, str] = {
    "voluntary_ctxt_switches": "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches": "nonvoluntary_ctxt_switches",
}


@dataclass
class _RawSample:
    """Raw records of one sample. ``-1`` marks an unavailable value."""

    procs: list[list[int]]
    proc_names: list[str]
    threads: list[list[int]]
    thread_names: list[str]
    files: list[str | None]
    """Contents of the extra files requested with the sample (``None`` if unreadable)."""


def _read(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return None


def _to_int(s: str) -> int:
    try:
        return int(s.split()[0])
    except (ValueError, IndexError):
        return _MISSING


def _parse_stat(text: str) -> tuple[str, dict[str, int]] | None:
    """Parse ``/proc/<pid>/stat``. Returns ``(comm, fields)`` or ``None`` if malformed."""
    start, end = text.find("("), text.rfind(")")
    if start < 0 or end < start:
        return None
    rest = text[end + 1 :].split()
    fields = {}
    for name, num in _STAT_FIELDS.items():
        idx = num - 3  # ``rest[0]`` is field 3 (state)
        fields[name] = _to_int(rest[idx]) if idx < len(rest) else _MISSING
    if fields["ppid"] == _MISSING:
        return None
    return text[start + 1 : end], fields


def _parse_keys(
    text: str, keys: dict[str, str], out: list[int], index: dict[str, int]
) -> None:
    """Parse ``Key: value`` lines, storing the listed keys into ``out``."""
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and (name := keys.get(key)) is not None:
            out[index[name]] = _to_int(value)


def _list_ids(path: str) -> list[int]:
    # Directory order depends on the filesystem; ``/proc`` lists IDs ascending.
    try:
        return sorted(int(n) for n in os.listdir(path) if n.isdigit())
    except OSError:
        return []


def _read_threads(
    proc_root: str, pid: int, threads: list[list[int]], names: list[str]
) -> None:
    task_dir = f"{proc_root}/{pid}/task"
    for tid in _list_ids(task_dir):
        d = f"{task_dir}/{tid}"
        if (text := _read(f"{d}/stat")) is None or (
            parsed := _parse_stat(text)
        ) is None:
            continue
        comm, f = parsed
        rec = [_MISSING] * len(_THREAD_FIELDS)
        rec[_T["pid"]] = pid
        rec[_T["tid"]] = tid
        for name in ("minflt", "majflt", "utime", "stime", "processor", "starttime"):
            rec[_T[name]] = f[name]
        if (text := _read(f"{d}/status")) is not None:
            _parse_keys(text, _THREAD_STATUS_KEYS, rec, _T)
        if (text := _read(f"{d}/schedstat")) is not None:
            for name, value in zip(
                ("run_ns", "wait_ns", "timeslices"), text.split(), strict=False
            ):
                rec[_T[name]] = _to_int(value)
        threads.append(rec)
        names.append(comm)


def _read_process(
    proc_root: str, pid: int, smaps_rollup: bool
) -> tuple[str, list[int]] | None:
    d = f"{proc_root}/{pid}"
    if (text := _read(f"{d}/stat")) is None or (parsed := _parse_stat(text)) is None:
        return None
    comm, f = parsed
    rec = [_MISSING] * len(_PROC_FIELDS)
    rec[_P["pid"]] = pid
    for name, value in f.items():
        if name in _P:
            rec[_P[name]] = value
    for path, keys in (("status", _PROC_STATUS_KEYS), ("io", _IO_KEYS)):
        if (text := _read(f"{d}/{path}")) is not None:
            _parse_keys(text, keys, rec, _P)
    if smaps_rollup and (text := _read(f"{d}/smaps_rollup")) is not None:
        _parse_keys(text, _SMAPS_KEYS, rec, _P)
    return comm, rec


def _sample_py(
    pids: Sequence[int],
    threads: bool = True,
    smaps_rollup: bool = False,
    proc_root: str = "/proc",
    files: Sequence[str] = (),
) -> _RawSample:
    """Read the counters of ``pids`` and their threads, and the contents of ``files``.

    Unreadable processes are skipped.
    """
    out = _RawSample([], [], [], [], [_read(f) for f in files])
    for pid in pids:
        if (r := _read_process(proc_root, pid, smaps_rollup)) is None:
            continue
        out.proc_names.append(r[0])
        out.procs.append(r[1])
        if threads:
            _read_threads(proc_root, pid, out.threads, out.thread_names)
    return out


def _read_parents_py(
    pids: Sequence[int], proc_root: str = "/proc"
) -> list[tuple[int, int]]:
    """``(ppid, pgid)`` of each process, from its leader thread's ``stat``.

    ``(-1, -1)`` if unreadable.
    """
    out = []
    for pid in pids:
        text = _read(f"{proc_root}/{pid}/task/{pid}/stat")
        parsed = _parse_stat(text) if text is not None else None
        out.append(
            (parsed[1]["ppid"], parsed[1]["pgid"]) if parsed else (_MISSING, _MISSING)
        )
    return out


def _walk_children_py(root_pid: int, proc_root: str = "/proc") -> list[int] | None:
    """The root and its descendants via ``task/<tid>/children``; ``None`` if unsupported."""
    if not os.access(f"{proc_root}/{root_pid}/task/{root_pid}/children", os.R_OK):
        return None
    seen, queue, out = {root_pid}, [root_pid], []
    while queue:
        pid = queue.pop(0)
        out.append(pid)
        for tid in _list_ids(f"{proc_root}/{pid}/task"):
            text = _read(f"{proc_root}/{pid}/task/{tid}/children") or ""
            for c in (int(x) for x in text.split()):
                if c not in seen:
                    seen.add(c)
                    queue.append(c)
    return out


################################################################################
# Native reader
################################################################################


def _load_native() -> ModuleType | None:
    """Load the native reader from ``spdl.io`` if it is installed and its layout matches."""
    try:
        mod = importlib.import_module(
            "spdl.io.lib._procfs"
        )  # @manual=//spdl/io/lib:_procfs
    except ImportError:
        return None
    if (
        tuple(mod.PROC_FIELDS) != _PROC_FIELDS
        or tuple(mod.THREAD_FIELDS) != _THREAD_FIELDS
    ):
        _LG.warning(
            "The native procfs reader has a different layout; using the Python reader."
        )
        return None
    return mod


def _split(buf: bytes, width: int) -> list[list[int]]:
    values = memoryview(buf).cast("q").tolist()
    return [values[i : i + width] for i in range(0, len(values), width)]


class _Reader:
    """Selects the native or the Python implementation of the three readers."""

    def __init__(self, native: ModuleType | None, proc_root: str) -> None:
        self.native = native
        self.proc_root = proc_root

    def sample(
        self,
        pids: Sequence[int],
        threads: bool,
        smaps_rollup: bool,
        files: Sequence[str] = (),
    ) -> _RawSample:
        if (n := self.native) is None:
            return _sample_py(pids, threads, smaps_rollup, self.proc_root, files)
        procs, thr, names, contents = n._sample(
            pids, threads, smaps_rollup, self.proc_root, files
        )
        p = _split(procs, len(_PROC_FIELDS))
        t = _split(thr, len(_THREAD_FIELDS))
        all_names = names.decode("utf-8", errors="replace").split("\0")
        return _RawSample(
            p,
            all_names[: len(p)],
            t,
            all_names[len(p) : len(p) + len(t)],
            [
                None if c is None else c.decode("utf-8", errors="replace")
                for c in contents
            ],
        )

    def list_pids(self) -> list[int]:
        if (n := self.native) is None:
            return _list_ids(self.proc_root)
        return memoryview(n._list_pids(self.proc_root)).cast("q").tolist()

    def read_parents(self, pids: Sequence[int]) -> list[tuple[int, int]]:
        if (n := self.native) is None:
            return _read_parents_py(pids, self.proc_root)
        values = memoryview(n._read_parents(pids, self.proc_root)).cast("q").tolist()
        return list(zip(values[::2], values[1::2], strict=True))

    def walk_children(self, root_pid: int) -> list[int] | None:
        if (n := self.native) is None:
            return _walk_children_py(root_pid, self.proc_root)
        buf = n._walk_children(root_pid, self.proc_root)
        return None if buf is None else memoryview(buf).cast("q").tolist()


class _FamilyTracker:
    """Find the processes to monitor: a root and its descendants, or a process group.

    Uses the kernel's ``children`` files when present, on every call. Without them the
    family is found from the ppid of every process in ``/proc``, which is expensive on a
    busy host: listing ``/proc`` and reading a ``stat`` cost about 6 us and 15 us of kernel
    time per process. So that scan runs only every ``discovery_interval`` seconds, and in
    between the previous family is reused. The scan reads ``stat`` only for PIDs that
    appeared since the previous scan or whose cached parent has left ``/proc``, and
    re-reads all of them every ``rescan_every`` scans to bound the effect of PID reuse. A
    scan is also triggered when a known member could not be read, since a worker that
    exited may have been replaced.

    With ``pgid``, the members are the processes of that process group instead, found by the
    same scan (the ``children`` files cannot tell process groups).
    """

    def __init__(
        self,
        root_pid: int,
        reader: _Reader,
        include_descendants: bool = True,
        discovery_interval: float = 30.0,
        rescan_every: int = 10,
        pgid: int | None = None,
    ) -> None:
        self.root_pid = root_pid
        self.reader = reader
        self.include_descendants = include_descendants
        self.discovery_interval = discovery_interval
        self.rescan_every = rescan_every
        self.pgid = pgid
        self._parents: dict[int, tuple[int, int]] = {}
        self._scans = 0
        self._family: list[int] = []
        self._last_scan: float | None = None
        self._stale = False
        self.last_scanned = 0

    def family(self) -> list[int]:
        if self.pgid is None and not self.include_descendants:
            return [self.root_pid]
        if (
            self.pgid is None
            and (pids := self.reader.walk_children(self.root_pid)) is not None
        ):
            self.last_scanned = 0
            return pids
        now = time.monotonic()
        if (
            self._last_scan is None
            or self._stale
            or now - self._last_scan >= self.discovery_interval
        ):
            self._last_scan = now
            self._stale = False
            self._family = self._scan()
        else:
            self.last_scanned = 0
        return self._family

    def report_missing(self) -> None:
        """Mark the family stale because a member could not be read (it exited)."""
        self._stale = True

    def _scan(self) -> list[int]:
        self._scans += 1
        if self.rescan_every > 0 and self._scans % self.rescan_every == 0:
            self._parents.clear()
        current = self.reader.list_pids()
        alive = set(current)
        # A cached entry is stale when its parent has left ``/proc``: the process was
        # re-parented, or its PID was reused by an unrelated process. Read it again.
        known = {p: v for p, v in self._parents.items() if v[0] in alive or v[0] == 0}
        new = [p for p in current if p not in known]
        self.last_scanned = len(new)
        fresh = dict(zip(new, self.reader.read_parents(new), strict=True))
        self._parents = {p: fresh[p] if p in fresh else known[p] for p in current}
        if self.pgid is not None:
            return [p for p, (_, g) in self._parents.items() if g == self.pgid]
        children: dict[int, list[int]] = {}
        for pid, (ppid, _) in self._parents.items():
            children.setdefault(ppid, []).append(pid)
        # ``seen`` ends the walk even if reused PIDs form a cycle through the root.
        seen, out, queue = {self.root_pid}, [], [self.root_pid]
        while queue:
            pid = queue.pop()
            out.append(pid)
            for child in children.get(pid, ()):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        return out


################################################################################
# cgroup and PSI
################################################################################


def _parse_pressure(text: str | None) -> dict[str, float] | None:
    """Parse a PSI file (``cpu.pressure``, ``/proc/pressure/io``, ...).

    Returns ``{"some_avg10": ..., "some_avg60": ..., "some_avg300": ..., "some_total": ...,
    "full_...": ...}`` with ``total`` in microseconds, or ``None`` if unavailable.
    """
    if text is None:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        for item in rest.split():
            key, sep, value = item.partition("=")
            if not sep:
                continue
            try:
                out[f"{kind}_{key}"] = float(value)
            except ValueError:
                continue
    return out or None


def _parse_flat_keyed(text: str | None) -> dict[str, int]:
    """Parse ``key value`` lines (``cpu.stat``, ``memory.stat``, ``memory.events``)."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out


class _CgroupReader:
    """Read the CPU, memory and pressure files of this process's cgroup.

    The cgroup is located by ``_locate_cgroup``.
    """

    def __init__(self, proc_root: str | None = None, pid: str = "self") -> None:
        loc = _locate_cgroup(proc_root, pid)
        self.version: int | None = None if loc is None else loc.version
        self.path: str | None = None if loc is None else loc.path
        self._dirs: dict[str, str] = {} if loc is None else dict(loc.dirs)

    def files(self) -> list[str]:
        """Paths of the files :py:meth:`parse` needs, in the order it expects them."""
        if self.version == 2:
            d = self._dirs["cpu"]
            return [f"{d}/{name}" for name in _V2_FILES]
        if self.version == 1:
            return [
                f"{self._dirs[ctrl]}/{name}" if ctrl in self._dirs else ""
                for ctrl, name in _V1_FILES
            ]
        return []

    def parse(self, contents: Sequence[str | None]) -> dict[str, object] | None:
        """Parse the contents of :py:meth:`files` into counters in microseconds and bytes."""
        if self.version is None:
            return None
        if self.version == 2:
            return _parse_v2(dict(zip(_V2_FILES, contents, strict=True)))
        return _parse_v1(dict(zip((n for _, n in _V1_FILES), contents, strict=True)))

    def read(self) -> dict[str, object] | None:
        """Read and parse the cgroup files."""
        return self.parse([_read(p) if p else None for p in self.files()])


_V2_FILES: tuple[str, ...] = (
    "cpu.stat",
    "memory.stat",
    "memory.events",
    "memory.current",
    "memory.max",
    "cpu.pressure",
    "memory.pressure",
    "io.pressure",
)

_V1_FILES: tuple[tuple[str, str], ...] = (
    ("cpu", "cpu.stat"),
    ("cpuacct", "cpuacct.usage"),
    ("memory", "memory.stat"),
    ("memory", "memory.usage_in_bytes"),
    ("memory", "memory.limit_in_bytes"),
)


def _parse_v2(f: dict[str, str | None]) -> dict[str, object]:
    cpu = _parse_flat_keyed(f["cpu.stat"])
    mem = _parse_flat_keyed(f["memory.stat"])
    events = _parse_flat_keyed(f["memory.events"])
    return {
        "cpu_usage_usec": cpu.get("usage_usec"),
        "cpu_user_usec": cpu.get("user_usec"),
        "cpu_system_usec": cpu.get("system_usec"),
        "nr_periods": cpu.get("nr_periods"),
        "nr_throttled": cpu.get("nr_throttled"),
        "throttled_usec": cpu.get("throttled_usec"),
        "memory_current": _parse_int(f["memory.current"]),
        "memory_max": _parse_int(f["memory.max"]),
        "memory_anon": mem.get("anon"),
        "memory_file": mem.get("file"),
        "oom_kill": events.get("oom_kill"),
        "psi": {
            res: _parse_pressure(f[f"{res}.pressure"])
            for res in ("cpu", "memory", "io")
        },
    }


def _parse_v1(f: dict[str, str | None]) -> dict[str, object]:
    cpu = _parse_flat_keyed(f["cpu.stat"])
    mem = _parse_flat_keyed(f["memory.stat"])
    usage_ns = _parse_int(f["cpuacct.usage"])
    throttled_ns = cpu.get("throttled_time")
    return {
        "cpu_usage_usec": None if usage_ns is None else usage_ns // 1000,
        "cpu_user_usec": None,
        "cpu_system_usec": None,
        "nr_periods": cpu.get("nr_periods"),
        "nr_throttled": cpu.get("nr_throttled"),
        "throttled_usec": None if throttled_ns is None else throttled_ns // 1000,
        "memory_current": _parse_int(f["memory.usage_in_bytes"]),
        "memory_max": _parse_int(f["memory.limit_in_bytes"]),
        "memory_anon": mem.get("rss"),
        "memory_file": mem.get("cache"),
        "oom_kill": None,
        "psi": {"cpu": None, "memory": None, "io": None},
    }


def _parse_int(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None  # e.g. ``max`` in ``memory.max``
