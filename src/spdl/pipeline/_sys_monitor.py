# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Sample process, thread and cgroup counters of a pipeline for performance debugging."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import inspect
import json
import logging
import os
import re
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Literal

from spdl.pipeline._bg_task import BackgroundTask
from spdl.pipeline._linux_utils import (
    _CgroupReader,
    _FamilyTracker,
    _load_native,
    _parse_pressure,
    _PROC_FIELDS,
    _RawSample,
    _Reader,
    _THREAD_FIELDS,
)

__all__ = [
    "CgroupStats",
    "PressureStats",
    "ProcessStats",
    "SystemMonitor",
    "SystemStats",
    "ThreadStats",
]

_LG: logging.Logger = logging.getLogger(__name__)

_DEFAULT_INTERVAL_SEC: float = 60.0
_THREAD_INDEX: re.Pattern[str] = re.compile(r"(?<=[A-Za-z_])\d+$")
_RESOURCES = ("cpu", "memory", "io")
_warned: set[str] = set()


def _warn_once(key: str, msg: str, *args: object) -> None:
    if key not in _warned:
        _warned.add(key)
        _LG.warning(msg, *args)


_P = {name: i for i, name in enumerate(_PROC_FIELDS)}
_T = {name: i for i, name in enumerate(_THREAD_FIELDS)}


@dataclass
class ProcessStats:
    """Counters of one process over the sampling interval.

    Counters (faults, CPU time, context switches, I/O) are increases over the interval; memory
    values are as of the end of the interval. ``None`` means the value is unavailable on this
    kernel or to this user, never zero.

    .. versionadded:: 0.9.0
    """

    pid: int
    """Process ID."""
    ppid: int
    """Parent process ID."""
    name: str
    """The process's ``comm`` (executable name, at most 15 bytes)."""
    new: bool
    """The process was not seen in the previous sample, so its counters cover its whole
    life rather than the interval."""
    minflt: int | None
    """Minor page faults: a page was mapped without disk I/O, such as first touch of
    freshly allocated memory."""
    majflt: int | None
    """Major page faults: the page had to be read from disk or swap."""
    utime: float | None
    """CPU time in user mode, in seconds."""
    stime: float | None
    """CPU time in kernel mode, in seconds. Includes page-fault handling and syscalls."""
    cminflt: int | None
    """Minor faults of child processes that exited and were reaped in the interval."""
    cmajflt: int | None
    """Major faults of child processes that exited and were reaped in the interval."""
    cutime: float | None
    """User CPU time, in seconds, of child processes reaped in the interval."""
    cstime: float | None
    """Kernel CPU time, in seconds, of child processes reaped in the interval."""
    voluntary_ctxt_switches: int | None
    """Context switches because the process waited (I/O, lock, sleep)."""
    nonvoluntary_ctxt_switches: int | None
    """Context switches because the scheduler preempted the process."""
    rchar: int | None
    """Bytes read through syscalls, including from the page cache."""
    wchar: int | None
    """Bytes written through syscalls."""
    read_bytes: int | None
    """Bytes the process caused to be read from storage."""
    write_bytes: int | None
    """Bytes the process caused to be written to storage."""
    num_threads: int | None
    """Number of threads at the end of the interval."""
    rss: int | None
    """Resident memory, in bytes."""
    rss_anon: int | None
    """Resident anonymous memory (heap, stacks, private mappings), in bytes."""
    rss_file: int | None
    """Resident file-backed memory, in bytes."""
    rss_shmem: int | None
    """Resident shared memory (``shm``, ``tmpfs``, shared anonymous), in bytes."""
    peak_rss: int | None
    """Peak resident memory over the process's life (``VmHWM``), in bytes."""
    swap: int | None
    """Swapped-out memory, in bytes."""
    pss: int | None = None
    """Proportional set size, in bytes. Only with ``smaps_rollup=True``."""
    pss_anon: int | None = None
    """Anonymous part of :py:attr:`pss`, in bytes. Only with ``smaps_rollup=True``."""
    anonymous: int | None = None
    """Anonymous memory from ``smaps_rollup``, in bytes. Only with ``smaps_rollup=True``."""
    private: int | None = None
    """Memory exclusive to the process (``Private_Clean + Private_Dirty``), in bytes: what
    would be freed if it exited. Only with ``smaps_rollup=True``."""


@dataclass
class ThreadStats:
    """Counters of the threads of one process that share a name, over the interval.

    Threads are grouped by their OS name, which SPDL sets for its own threads. On Python
    < 3.14, other threads keep the executable's name (e.g. ``python3.12``) unless named
    explicitly. Counters of threads that exited during the interval are counted only in the
    process's totals.

    .. versionadded:: 0.9.0
    """

    pid: int
    """Process ID."""
    name: str
    """The threads' OS name (``comm``)."""
    num_threads: int
    """Number of live threads with this name."""
    minflt: int | None
    """Minor page faults."""
    majflt: int | None
    """Major page faults."""
    utime: float | None
    """CPU time in user mode, in seconds."""
    stime: float | None
    """CPU time in kernel mode, in seconds."""
    voluntary_ctxt_switches: int | None
    """Voluntary context switches."""
    nonvoluntary_ctxt_switches: int | None
    """Involuntary context switches (preemptions)."""
    run_time: float | None
    """Time on a CPU, in seconds (``schedstat``)."""
    run_delay: float | None
    """Time runnable but waiting for a CPU, in seconds (``schedstat``). High values mean
    the threads compete for CPUs, for example because of a CPU quota."""


@dataclass
class PressureStats:
    """Pressure stall information (PSI) of one resource.

    ``some`` is the share of time at least one task was stalled on the resource; ``full``
    the share of time all non-idle tasks were stalled at once.

    .. versionadded:: 0.9.0
    """

    some_avg10: float | None
    """Kernel's 10-second running average of ``some``, in percent."""
    some: float | None
    """Seconds with ``some`` stall during the interval."""
    full_avg10: float | None
    """Kernel's 10-second running average of ``full``, in percent."""
    full: float | None
    """Seconds with ``full`` stall during the interval."""


@dataclass
class CgroupStats:
    """Counters of the cgroup of the monitoring process, over the interval.

    .. versionadded:: 0.9.0
    """

    version: int
    """cgroup hierarchy version (1 or 2)."""
    path: str
    """The cgroup path."""
    cpu_usage: float | None
    """CPU time used by the cgroup, in seconds."""
    cpu_user: float | None
    """User CPU time, in seconds (cgroup v2)."""
    cpu_system: float | None
    """Kernel CPU time, in seconds (cgroup v2)."""
    nr_periods: int | None
    """CPU quota enforcement periods that elapsed."""
    nr_throttled: int | None
    """Periods in which the cgroup ran out of CPU quota and was throttled."""
    throttled_time: float | None
    """Time the cgroup was throttled, in seconds."""
    memory_current: int | None
    """Memory charged to the cgroup, in bytes, including page cache."""
    memory_max: int | None
    """Memory limit, in bytes. ``None`` if unlimited."""
    memory_anon: int | None
    """Anonymous memory charged to the cgroup, in bytes."""
    memory_file: int | None
    """Page cache charged to the cgroup, in bytes."""
    oom_kill: int | None
    """Processes killed by the OOM killer in the interval (cgroup v2)."""
    cpu_pressure: PressureStats | None
    """CPU pressure stall (cgroup v2 with PSI)."""
    memory_pressure: PressureStats | None
    """Memory pressure stall (cgroup v2 with PSI)."""
    io_pressure: PressureStats | None
    """I/O pressure stall (cgroup v2 with PSI)."""


@dataclass
class SystemStats:
    """One sample of :py:class:`SystemMonitor`.

    .. versionadded:: 0.9.0
    """

    timestamp: float
    """Wall-clock time of the sample (seconds since the epoch)."""
    interval: float
    """Seconds since the previous sample. Counters are increases over this interval."""
    root_pid: int
    """The process whose family is monitored."""
    processes: list[ProcessStats]
    """The root process and its descendants."""
    threads: list[ThreadStats]
    """Threads of the processes, grouped by process and name. Empty with ``threads=False``."""
    cgroup: CgroupStats | None
    """The monitoring process's cgroup, or ``None`` if it cannot be read."""
    host_pressure: dict[str, PressureStats | None] = field(default_factory=dict)
    """Host-wide PSI (``/proc/pressure``) for ``"cpu"``, ``"memory"`` and ``"io"``."""
    sample_time: float = 0.0
    """Seconds spent collecting this sample."""
    backend: str = "python"
    """``"native"`` or ``"python"``: which reader collected the sample."""

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dictionary with every process and thread group.

        This is the full detail, tens of kilobytes for a process family with many threads.
        For a log line or a table row per interval, use :py:meth:`summary`.
        """
        return dataclasses.asdict(self)

    def summary(self, top_threads: int = 8) -> dict[str, object]:
        """Aggregate the sample into one compact, JSON-serializable record.

        Counters are summed over the processes; ``minflt_per_process`` gives the spread of
        minor faults over the processes other than the root, which shows a split between
        workers; ``top_threads`` thread groups are merged by name, without a trailing index,
        across processes and ranked by CPU time. The cgroup and host pressure are included
        as they are. The record is about 2 KB, independent of the number of processes and
        threads.

        ``rss_anon`` sums each process's resident anonymous memory, which counts pages that
        forked processes still share once per process. The cgroup's ``memory_anon`` is the
        deduplicated total.

        Args:
            top_threads: The number of thread groups to include.
        """
        procs = self.processes

        def total(name: str) -> float | int | None:
            values = [getattr(p, name) for p in procs if getattr(p, name) is not None]
            return sum(values) if values else None

        children = sorted(
            p.minflt for p in procs if p.pid != self.root_pid and p.minflt is not None
        )
        groups: dict[str, collections.Counter[str]] = {}
        for t in self.threads:
            # ``spdl_worker_t3`` and ``spdl_worker_t12`` form one group.
            g = groups.setdefault(_THREAD_INDEX.sub("", t.name), collections.Counter())
            g["num_threads"] += t.num_threads
            for k in ("utime", "stime", "minflt", "run_delay"):
                g[k] += getattr(t, k) or 0
        top = sorted(groups.items(), key=lambda kv: -(kv[1]["utime"] + kv[1]["stime"]))
        return {
            "timestamp": self.timestamp,
            "interval": self.interval,
            "root_pid": self.root_pid,
            "num_processes": len(procs),
            "num_new_processes": sum(p.new for p in procs),
            **{
                k: total(k)
                for k in (
                    "num_threads",
                    "utime",
                    "stime",
                    "minflt",
                    "majflt",
                    "voluntary_ctxt_switches",
                    "nonvoluntary_ctxt_switches",
                    "read_bytes",
                    "write_bytes",
                    "rss",
                    "rss_anon",
                    "pss",
                )
            },
            "rss_anon_max": max(
                (p.rss_anon for p in procs if p.rss_anon is not None), default=None
            ),
            "minflt_per_process": (
                {
                    "min": children[0],
                    "median": statistics.median(children),
                    "max": children[-1],
                }
                if children
                else None
            ),
            "top_threads": [{"name": n, **g} for n, g in top[:top_threads]],
            "cgroup": None if self.cgroup is None else dataclasses.asdict(self.cgroup),
            "host_pressure": {
                k: None if v is None else dataclasses.asdict(v)
                for k, v in self.host_pressure.items()
            },
            "sample_time": self.sample_time,
            "backend": self.backend,
        }


################################################################################
# Sampler
################################################################################


def _delta(cur: int, prev: int | None) -> int | None:
    if cur < 0 or (prev is not None and prev < 0):
        return None
    return cur if prev is None else max(0, cur - prev)


def _scaled(value: int | None, scale: float) -> float | None:
    return None if value is None else value * scale


def _gauge(value: int, scale: int) -> int | None:
    return None if value < 0 else value * scale


def _pressure(
    cur: dict[str, float] | None, prev: dict[str, float] | None
) -> PressureStats | None:
    if cur is None:
        return None

    def total(kind: str) -> float | None:
        c = cur.get(f"{kind}_total")
        if c is None:
            return None
        p = (prev or {}).get(f"{kind}_total")
        return None if p is None else max(0.0, c - p) / 1e6

    return PressureStats(
        some_avg10=cur.get("some_avg10"),
        some=total("some"),
        full_avg10=cur.get("full_avg10"),
        full=total("full"),
    )


def _private(rec: list[int]) -> int | None:
    clean, dirty = rec[_P["private_clean_kb"]], rec[_P["private_dirty_kb"]]
    return None if clean < 0 or dirty < 0 else (clean + dirty) * 1024


def _opt_int(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _cg_delta(
    cur: dict[str, object], prev: dict[str, object] | None, key: str
) -> int | None:
    c = cur.get(key)
    p = (prev or {}).get(key)
    if not isinstance(c, int) or not isinstance(p, int):
        return None
    return max(0, c - p)


class _Sampler:
    """Collect raw counters and turn consecutive samples into :py:class:`SystemStats`.

    Synchronous; :py:class:`SystemMonitor` calls :py:meth:`sample` through
    ``loop.run_in_executor``, off the event loop.
    """

    def __init__(
        self,
        root_pid: int | None = None,
        *,
        include_descendants: bool = True,
        threads: bool = True,
        smaps_rollup: bool = False,
        cgroup: bool = True,
        backend: Literal["auto", "native", "python"] = "auto",
        discovery_interval: float = 30.0,
        proc_root: str = "/proc",
    ) -> None:
        native = None if backend == "python" else _load_native()
        if backend == "native" and native is None:
            raise RuntimeError(
                "The native procfs reader is unavailable. Install `spdl.io` with its native "
                "extensions, or use backend='auto'."
            )
        self.backend: str = "python" if native is None else "native"
        self._reader = _Reader(native, proc_root)
        self._root = os.getpid() if root_pid is None else root_pid
        self._family = _FamilyTracker(
            self._root, self._reader, include_descendants, discovery_interval
        )
        self._threads = threads
        self._smaps = smaps_rollup
        self._cgroup = _CgroupReader(proc_root) if cgroup else None
        self._cg_files = self._cgroup.files() if self._cgroup is not None else []
        # Read together with the process files, so the whole sample takes the GIL once.
        self._files = self._cg_files + [f"{proc_root}/pressure/{r}" for r in _RESOURCES]
        self._clk = 1.0 / os.sysconf("SC_CLK_TCK")
        self._page = os.sysconf("SC_PAGE_SIZE")
        self._prev_t: float | None = None
        self._prev_procs: dict[int, list[int]] = {}
        self._prev_threads: dict[tuple[int, int], list[int]] = {}
        self._prev_cg: dict[str, object] | None = None
        self._prev_host: dict[str, dict[str, float] | None] = {}

    def sample(self) -> SystemStats | None:
        """Take a sample. Returns ``None`` for the first call, which only sets the baseline."""
        t0 = time.monotonic()
        family = self._family.family()
        raw = self._reader.sample(family, self._threads, self._smaps, self._files)
        if len(raw.procs) < len(family):
            self._family.report_missing()
        n_cg = len(self._cg_files)
        cg = self._cgroup.parse(raw.files[:n_cg]) if self._cgroup is not None else None
        host = {
            r: _parse_pressure(text)
            for r, text in zip(_RESOURCES, raw.files[n_cg:], strict=True)
        }
        now = time.monotonic()
        try:
            if self._prev_t is None:
                return None
            return SystemStats(
                timestamp=time.time(),
                interval=now - self._prev_t,
                root_pid=self._root,
                processes=self._processes(raw),
                threads=self._thread_groups(raw),
                cgroup=self._cgroup_stats(cg),
                host_pressure={
                    r: _pressure(host[r], self._prev_host.get(r)) for r in host
                },
                sample_time=now - t0,
                backend=self.backend,
            )
        finally:
            self._prev_t = now
            self._prev_procs = {rec[_P["pid"]]: rec for rec in raw.procs}
            self._prev_threads = {
                (rec[_T["pid"]], rec[_T["tid"]]): rec for rec in raw.threads
            }
            self._prev_cg = cg
            self._prev_host = host

    def _processes(self, raw: _RawSample) -> list[ProcessStats]:
        out = []
        for name, rec in zip(raw.proc_names, raw.procs, strict=True):
            prev = self._prev_procs.get(rec[_P["pid"]])
            if prev is not None and prev[_P["starttime"]] != rec[_P["starttime"]]:
                prev = None  # PID reused

            def d(
                key: str, rec: list[int] = rec, prev: list[int] | None = prev
            ) -> int | None:
                return _delta(rec[_P[key]], None if prev is None else prev[_P[key]])

            def kb(key: str, rec: list[int] = rec) -> int | None:
                return _gauge(rec[_P[key]], 1024)

            out.append(
                ProcessStats(
                    pid=rec[_P["pid"]],
                    ppid=rec[_P["ppid"]],
                    name=name,
                    new=prev is None,
                    minflt=d("minflt"),
                    majflt=d("majflt"),
                    utime=_scaled(d("utime"), self._clk),
                    stime=_scaled(d("stime"), self._clk),
                    cminflt=d("cminflt"),
                    cmajflt=d("cmajflt"),
                    cutime=_scaled(d("cutime"), self._clk),
                    cstime=_scaled(d("cstime"), self._clk),
                    voluntary_ctxt_switches=d("voluntary_ctxt_switches"),
                    nonvoluntary_ctxt_switches=d("nonvoluntary_ctxt_switches"),
                    rchar=d("rchar"),
                    wchar=d("wchar"),
                    read_bytes=d("read_bytes"),
                    write_bytes=d("write_bytes"),
                    num_threads=_gauge(rec[_P["num_threads"]], 1),
                    rss=kb("vm_rss_kb")
                    if rec[_P["vm_rss_kb"]] >= 0
                    else _gauge(rec[_P["rss_pages"]], self._page),
                    rss_anon=kb("rss_anon_kb"),
                    rss_file=kb("rss_file_kb"),
                    rss_shmem=kb("rss_shmem_kb"),
                    peak_rss=kb("vm_hwm_kb"),
                    swap=kb("vm_swap_kb"),
                    pss=kb("pss_kb"),
                    pss_anon=kb("pss_anon_kb"),
                    anonymous=kb("anonymous_kb"),
                    private=_private(rec),
                )
            )
        return out

    def _thread_groups(self, raw: _RawSample) -> list[ThreadStats]:
        keys = (
            "minflt",
            "majflt",
            "utime",
            "stime",
            "voluntary_ctxt_switches",
            "nonvoluntary_ctxt_switches",
            "run_ns",
            "wait_ns",
        )
        groups: dict[tuple[int, str], list[int | None]] = {}
        counts: dict[tuple[int, str], int] = {}
        for name, rec in zip(raw.thread_names, raw.threads, strict=True):
            pid = rec[_T["pid"]]
            prev = self._prev_threads.get((pid, rec[_T["tid"]]))
            if prev is not None and prev[_T["starttime"]] != rec[_T["starttime"]]:
                prev = None  # TID reused, e.g. the leader thread of a reused PID
            init: list[int | None] = [None] * len(keys)
            acc = groups.setdefault((pid, name), init)
            counts[(pid, name)] = counts.get((pid, name), 0) + 1
            for i, key in enumerate(keys):
                v = _delta(rec[_T[key]], None if prev is None else prev[_T[key]])
                # A thread that did not report a counter (for example, it exited during
                # the sample) is left out of that counter; the group's value is
                # unavailable only if no thread in it reported the counter.
                if v is not None:
                    total = acc[i]
                    acc[i] = v if total is None else total + v
        out = []
        for (pid, name), acc in groups.items():
            minflt, majflt, ut, st, vcsw, nvcsw, run_ns, wait_ns = acc
            out.append(
                ThreadStats(
                    pid=pid,
                    name=name,
                    num_threads=counts[(pid, name)],
                    minflt=minflt,
                    majflt=majflt,
                    utime=_scaled(ut, self._clk),
                    stime=_scaled(st, self._clk),
                    voluntary_ctxt_switches=vcsw,
                    nonvoluntary_ctxt_switches=nvcsw,
                    run_time=_scaled(run_ns, 1e-9),
                    run_delay=_scaled(wait_ns, 1e-9),
                )
            )
        return out

    def _cgroup_stats(self, cg: dict[str, object] | None) -> CgroupStats | None:
        if cg is None or (reader := self._cgroup) is None or reader.version is None:
            return None
        prev = self._prev_cg
        psi = cg.get("psi") or {}
        prev_psi = (prev or {}).get("psi") or {}
        assert isinstance(psi, dict) and isinstance(prev_psi, dict)
        mem_max = cg.get("memory_max")
        return CgroupStats(
            version=reader.version,
            path=reader.path or "",
            cpu_usage=_scaled(_cg_delta(cg, prev, "cpu_usage_usec"), 1e-6),
            cpu_user=_scaled(_cg_delta(cg, prev, "cpu_user_usec"), 1e-6),
            cpu_system=_scaled(_cg_delta(cg, prev, "cpu_system_usec"), 1e-6),
            nr_periods=_cg_delta(cg, prev, "nr_periods"),
            nr_throttled=_cg_delta(cg, prev, "nr_throttled"),
            throttled_time=_scaled(_cg_delta(cg, prev, "throttled_usec"), 1e-6),
            memory_current=_opt_int(cg.get("memory_current")),
            memory_max=_opt_int(mem_max),
            memory_anon=_opt_int(cg.get("memory_anon")),
            memory_file=_opt_int(cg.get("memory_file")),
            oom_kill=_cg_delta(cg, prev, "oom_kill"),
            cpu_pressure=_pressure(psi.get("cpu"), prev_psi.get("cpu")),
            memory_pressure=_pressure(psi.get("memory"), prev_psi.get("memory")),
            io_pressure=_pressure(psi.get("io"), prev_psi.get("io")),
        )


################################################################################
# Background task
################################################################################


def _sum(values: list[float | int | None]) -> float:
    return sum(v for v in values if v is not None)


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _summary(s: SystemStats) -> str:
    t = max(s.interval, 1e-9)
    procs = s.processes
    parts = [
        f"{len(procs)} processes, {sum(p.num_threads or 0 for p in procs)} threads",
        f"CPU user {_sum([p.utime for p in procs]) / t:.2f} "
        f"kernel {_sum([p.stime for p in procs]) / t:.2f} cores",
        f"faults minor {_sum([p.minflt for p in procs]) / t:,.0f}/s "
        f"major {_sum([p.majflt for p in procs]) / t:,.0f}/s",
        f"RSS {_fmt_bytes(_sum([p.rss for p in procs]))} "
        f"(anon {_fmt_bytes(_sum([p.rss_anon for p in procs]))})",
    ]
    if (cg := s.cgroup) is not None:
        if cg.nr_periods:
            parts.append(
                f"throttled {100 * (cg.nr_throttled or 0) / cg.nr_periods:.1f}% of periods"
            )
        psi = [
            f"{name} {100 * p.some / t:.1f}%"
            for name, p in (
                ("cpu", cg.cpu_pressure),
                ("memory", cg.memory_pressure),
                ("io", cg.io_pressure),
            )
            if p is not None and p.some is not None
        ]
        if psi:
            parts.append("stall " + " ".join(psi))
    return f"[SystemMonitor pid={s.root_pid} {s.interval:.1f}s] " + "; ".join(parts)


class SystemMonitor(BackgroundTask):
    """Periodically sample CPU, page faults, memory, I/O and cgroup pressure of a pipeline.

    A :py:class:`~spdl.pipeline.BackgroundTask` that reads the Linux ``/proc`` and cgroup files
    of a process and its descendants every ``interval`` seconds, and reports the increase of
    each counter as a :py:class:`SystemStats`. Run in the main process, it covers the main
    process, the forkserver and every worker of a ``.to()`` region, with per-process and
    per-thread page faults, user and kernel CPU time, context switches, resident and anonymous
    memory and I/O, plus the cgroup's CPU throttling, memory and pressure stall (PSI)::

        pipeline = build_pipeline(cfg, num_threads=8, background_tasks=[SystemMonitor])

    It can also run inside each region worker, which monitors that worker alone::

        builder.to(ProcessPoolExecutorConfig(max_workers=8, mp_context="forkserver"),
                   background_tasks=[partial(SystemMonitor, interval=10)])

    There it runs as long as the worker's nested pipeline: the worker's lifetime with a
    continuous source, otherwise one input stream, after which a new monitor takes a fresh
    baseline and reports one interval later. Use one placement or the other: a monitor in the
    main process already includes the workers.
    With the ``"forkserver"`` start method, a pipeline run by
    :py:func:`~spdl.pipeline.run_pipeline_in_subprocess` starts its region workers through
    the main process's forkserver, so they are not descendants of that subprocess: monitor
    from the main process, or pass the main process's ID as ``root_pid``.

    By default each sample is logged as one human-readable summary line. ``callback`` receives
    each full :py:class:`SystemStats`; to log or store a machine-readable record per interval,
    send :py:meth:`SystemStats.summary` (about 2 KB) rather than :py:meth:`SystemStats.to_dict`,
    whose per-process and per-thread detail grows to tens of kilobytes for a worker with
    hundreds of threads. ``output_path`` appends the full detail as JSON lines to a local
    file. Subclasses can override :py:meth:`interval_stats_callback`.

    The monitor is a coroutine on the pipeline's event loop and owns no thread or executor.
    Reading and parsing the files, and writing ``output_path``, are handed to
    ``loop.run_in_executor(executor, ...)``, so they never run on the loop. With the default
    ``executor=None`` that is the running loop's default executor: in a pipeline, the thread
    pool that runs the stages, so each sample briefly occupies one of its slots. With the
    native reader of ``spdl.io`` (used when available) a sample takes about 35 microseconds
    per thread monitored, mostly kernel time, with the GIL held only to hand over the
    arguments and the results: about 1 ms for a process with 20 threads, 18 ms for one with 500,
    and 24 ms for a family of 35 processes with 644 threads. The pure-Python fallback reader
    takes about twice as long without contention, but re-acquires the GIL for every file, and
    while other threads run Python code a sample can take seconds. Without the native reader,
    or to keep sampling out of the stages' pool, pass a dedicated executor; the caller owns it
    and shuts it down. ``callback`` runs on the event loop; keep it short or make it a
    coroutine that offloads its work. Without the kernel's ``children`` files, new processes
    are found by scanning ``/proc``; only processes that appeared since the previous sample
    are read.

    Linux only. On other platforms the monitor can be constructed and passed to a pipeline,
    but :py:meth:`run` logs a warning and returns without sampling, the way
    :py:class:`~spdl.pipeline.ProcessGroupStatsMonitor` skips with a warning where it
    cannot run.

    .. versionadded:: 0.9.0

    The arguments follow :py:class:`~spdl.pipeline.ProcessGroupStatsMonitor`: a ``callback``
    receiving each sample, and an ``interval`` of 60 seconds by default. For debugging, an
    interval of 10-20 seconds resolves the warm-up and epoch boundaries better.

    Args:
        callback: Called with each :py:class:`SystemStats`. May be a coroutine function.
        interval: Seconds between samples.
        output_path: Append each sample to this file as one JSON line. ``{pid}`` in the path is
            replaced with the monitoring process's ID, which gives each region worker its own
            file. A new file is created owner-read/write only (``0o600``); an existing file
            keeps its mode.
        root_pid: The process to monitor. Defaults to the process running the monitor.
        include_descendants: Also monitor the descendants of ``root_pid``.
        threads: Report per-thread counters, grouped by thread name.
        smaps_rollup: Read ``smaps_rollup`` for PSS. This walks every memory mapping of a
            process while holding its memory-map lock, which can delay that process's page
            faults, so it is off by default.
        backend: ``"native"`` to require the native reader, ``"python"`` to use the
            pure-Python one, or ``"auto"``.
        discovery_interval: Without the kernel's ``children`` files, how often (in seconds)
            to scan ``/proc`` for new descendants. The family is also re-scanned as soon as a
            known member exits.
        executor: Where to read the files and write ``output_path``. ``None`` uses the
            running loop's default executor. The monitor never creates or shuts down an
            executor.
    """

    def __init__(
        self,
        callback: Callable[[SystemStats], Awaitable[None] | None] | None = None,
        interval: float = _DEFAULT_INTERVAL_SEC,
        *,
        output_path: str | None = None,
        root_pid: int | None = None,
        include_descendants: bool = True,
        threads: bool = True,
        smaps_rollup: bool = False,
        backend: Literal["auto", "native", "python"] = "auto",
        discovery_interval: float = 30.0,
        executor: Executor | None = None,
    ) -> None:
        if interval <= 0:
            raise ValueError(f"`interval` must be positive. Got: {interval}.")
        self.interval = interval
        self._callback = callback
        self._output_path = output_path
        self._sampler_kwargs: dict[str, object] = {
            "root_pid": root_pid,
            "include_descendants": include_descendants,
            "threads": threads,
            "smaps_rollup": smaps_rollup,
            "backend": backend,
            "discovery_interval": discovery_interval,
        }
        self._executor = executor

    async def run(self) -> None:
        """Sample until cancelled. A last sample covering the partial interval is reported
        on cancellation. Returns at once, with a warning, on platforms other than Linux."""
        if not sys.platform.startswith("linux"):
            _LG.warning(
                "SystemMonitor reads Linux /proc and cgroup files; not sampling on %s.",
                sys.platform,
            )
            return
        loop = asyncio.get_running_loop()
        sampler: _Sampler | None = None
        try:
            sampler = await loop.run_in_executor(self._executor, self._make_sampler)
            await self._sample(sampler)
            while True:
                await asyncio.sleep(self.interval)
                await self._report(await self._sample(sampler))
        except asyncio.CancelledError:
            if sampler is not None:
                try:
                    await self._report(
                        await loop.run_in_executor(self._executor, sampler.sample)
                    )
                except Exception:
                    _LG.debug("The final system sample failed.", exc_info=True)
            raise

    def _make_sampler(self) -> _Sampler:
        return _Sampler(**self._sampler_kwargs)  # type: ignore[arg-type]

    async def _sample(self, sampler: _Sampler) -> SystemStats | None:
        # Best effort, as ProcessGroupStatsMonitor: a failed sample is skipped and warned
        # about once per error type, and the next interval tries again.
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, sampler.sample
            )
        except Exception as e:
            _warn_once(type(e).__name__, "System sample failed: %r", e)
            return None

    async def _report(self, stats: SystemStats | None) -> None:
        if stats is None:
            return
        try:
            await self.interval_stats_callback(stats)
        except Exception:
            _LG.exception("Failed to report system stats.")

    async def interval_stats_callback(self, stats: SystemStats) -> None:
        """Handle one sample.

        The default calls ``callback`` and appends to ``output_path`` if they are given, and
        logs a summary line if neither is. Override to send the stats elsewhere.
        """
        if self._callback is not None:
            if inspect.isawaitable(result := self._callback(stats)):
                await result
        if self._output_path is not None:
            path = self._output_path.replace("{pid}", str(os.getpid()))
            loop = asyncio.get_running_loop()
            # Serializing the full detail takes milliseconds; keep it off the loop too.
            await loop.run_in_executor(self._executor, _append_json, path, stats)
        if self._callback is None and self._output_path is None:
            _LG.info("%s", _summary(stats))


def _append_json(path: str, stats: SystemStats) -> None:
    _append(path, json.dumps(stats.to_dict()) + "\n")


def _append(path: str, line: str) -> None:
    # One ``write`` on an ``O_APPEND`` file keeps lines from processes sharing the file whole.
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)
