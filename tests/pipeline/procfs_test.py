# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the ``/proc`` and cgroup readers behind ``SystemMonitor``.

The fixture tests build a fake ``/proc`` tree in a temporary directory, so they cover odd
``comm`` values, missing keys and files, and both ways of finding the process family,
independently of the host kernel. Each runs against the Python reader and, when installed,
the native one.
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from typing import Literal
from unittest import mock

from parameterized import parameterized
from spdl.pipeline._common._thread_name import _os_thread_name, _set_os_thread_name
from spdl.pipeline._linux_utils import _cgroup as cgroup
from spdl.pipeline._linux_utils._procfs import (
    _CgroupReader,
    _FamilyTracker,
    _load_native,
    _parse_stat,
    _PROC_FIELDS,
    _Reader,
    _THREAD_FIELDS,
)
from spdl.pipeline._sys_monitor import _Sampler

_NATIVE = _load_native()
_BACKENDS: list[tuple[str]] = [("python",)] + ([("native",)] if _NATIVE else [])


def _stat(pid: int, comm: str, **f: int) -> str:
    """A ``stat`` line. Unlisted fields are 0; ``extra`` appends trailing fields."""
    fields = ["S"] + ["0"] * 49  # fields 3..52
    for name, num in {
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
        "rss": 24,
        "processor": 39,
    }.items():
        if name in f:
            fields[num - 3] = str(f[name])
    return f"{pid} ({comm}) " + " ".join(fields) + "\n"


def _write(root: str, rel: str, content: str) -> None:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fp:
        fp.write(content)


class _FakeProc:
    """A fake ``/proc``: 100 -> 101 -> 102 is the family, 200 is unrelated."""

    def __init__(self, root: str, children_files: bool = True) -> None:
        self.root = root
        self.children_files = children_files
        self.add(100, 1, "odd) name (x", threads={100: "main", 110: "spdl_worker_t1"})
        self.add(101, 100, "worker", threads={101: "worker"}, io=False)
        self.add(102, 101, "grandchild", threads={102: "gc"})
        self.add(200, 1, "other", threads={200: "other"})

    def add(
        self,
        pid: int,
        ppid: int,
        comm: str,
        threads: dict[int, str],
        io: bool = True,
        minflt: int = 1000,
        starttime: int = 5,
        pgid: int = 100,
        thread_minflt: int = 10,
    ) -> None:
        r = self.root
        _write(
            r,
            f"{pid}/stat",
            _stat(
                pid,
                comm,
                ppid=ppid,
                pgid=pgid,
                minflt=minflt,
                majflt=2,
                cminflt=30,
                utime=40,
                stime=50,
                num_threads=len(threads),
                starttime=starttime,
                rss=7,
                processor=3,
            ),
        )
        # ``RssShmem`` and ``VmSwap`` are left out, as on older kernels.
        _write(
            r,
            f"{pid}/status",
            "Name:\tx\nVmHWM:\t 2048 kB\nVmRSS:\t 1024 kB\nRssAnon:\t 512 kB\n"
            "RssFile:\t 256 kB\nvoluntary_ctxt_switches:\t11\n"
            "nonvoluntary_ctxt_switches:\t12\n",
        )
        if io:
            _write(
                r,
                f"{pid}/io",
                "rchar: 100\nwchar: 200\nread_bytes: 4096\nwrite_bytes: 0\n",
            )
        for tid, name in threads.items():
            _write(
                r,
                f"{pid}/task/{tid}/stat",
                _stat(
                    tid,
                    name,
                    ppid=ppid,
                    pgid=pgid,
                    minflt=thread_minflt,
                    utime=3,
                    starttime=starttime,
                ),
            )
            _write(r, f"{pid}/task/{tid}/status", "voluntary_ctxt_switches:\t5\n")
            _write(r, f"{pid}/task/{tid}/schedstat", "1000000 2000000 7\n")
            if self.children_files:
                kids = [
                    c for c, p in ((101, 100), (102, 101)) if p == pid and tid == pid
                ]
                _write(r, f"{pid}/task/{tid}/children", "".join(f"{c} " for c in kids))


def _backend(backend: str) -> Literal["native", "python"]:
    return "native" if backend == "native" else "python"


def _reader(backend: str, root: str) -> _Reader:
    return _Reader(_NATIVE if backend == "native" else None, root)


def _must_parse(text: str) -> tuple[str, dict[str, int]]:
    parsed = _parse_stat(text)
    assert parsed is not None
    return parsed


class ParseStatTest(unittest.TestCase):
    def test_comm_with_spaces_and_parentheses(self) -> None:
        """`comm` ends at the last `)`, keeping spaces and parentheses."""
        comm, f = _must_parse(_stat(7, "a) (b c)", ppid=3, minflt=9))
        self.assertEqual(comm, "a) (b c)")
        self.assertEqual((f["ppid"], f["minflt"]), (3, 9))

    def test_extra_and_missing_trailing_fields(self) -> None:
        """Extra trailing fields are ignored; missing ones read as unavailable."""
        line = _stat(7, "x", ppid=3, processor=5).rstrip("\n")
        _, f = _must_parse(line + " 1 2 3 4\n")
        self.assertEqual(f["processor"], 5)
        short = "7 (x) S 3 4 5 6 7 8 9 10 11 12 13 14\n"  # Ends at field 15 (stime).
        _, f = _must_parse(short)
        self.assertEqual((f["ppid"], f["stime"], f["processor"]), (3, 14, -1))

    def test_malformed(self) -> None:
        """A line without `(comm)` and fields after it is rejected."""
        self.assertIsNone(_parse_stat("garbage"))
        self.assertIsNone(_parse_stat("7 (x)"))


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class ReaderTest(unittest.TestCase):
    @parameterized.expand(_BACKENDS)
    def test_sample_records(self, backend: str) -> None:
        """Records hold the parsed counters; absent processes and files drop out."""
        with tempfile.TemporaryDirectory() as root:
            _FakeProc(root)
            raw = _reader(backend, root).sample([100, 101, 999], True, False, ["nope"])
        self.assertEqual(raw.proc_names, ["odd) name (x", "worker"])
        self.assertEqual(raw.files, [None])
        p = dict(zip(_PROC_FIELDS, raw.procs[0], strict=True))
        expected = {
            "pid": 100,
            "ppid": 1,
            "minflt": 1000,
            "cminflt": 30,
            "majflt": 2,
            "utime": 40,
            "stime": 50,
            "num_threads": 2,
            "starttime": 5,
            "rss_pages": 7,
            "vm_rss_kb": 1024,
            "rss_anon_kb": 512,
            "vm_hwm_kb": 2048,
            "voluntary_ctxt_switches": 11,
            "rchar": 100,
            "read_bytes": 4096,
            # Missing keys and files are unavailable, never zero.
            "rss_shmem_kb": -1,
            "vm_swap_kb": -1,
            "syscr": -1,
            "pss_kb": -1,
        }
        self.assertEqual({k: p[k] for k in expected}, expected)
        worker = dict(zip(_PROC_FIELDS, raw.procs[1], strict=True))
        self.assertEqual((worker["rchar"], worker["read_bytes"]), (-1, -1))
        self.assertEqual(raw.thread_names, ["main", "spdl_worker_t1", "worker"])
        t = dict(zip(_THREAD_FIELDS, raw.threads[1], strict=True))
        self.assertEqual(
            {
                k: t[k]
                for k in (
                    "pid",
                    "tid",
                    "minflt",
                    "utime",
                    "voluntary_ctxt_switches",
                    "nonvoluntary_ctxt_switches",
                    "run_ns",
                    "wait_ns",
                )
            },
            {
                "pid": 100,
                "tid": 110,
                "minflt": 10,
                "utime": 3,
                "voluntary_ctxt_switches": 5,
                "nonvoluntary_ctxt_switches": -1,
                "run_ns": 1000000,
                "wait_ns": 2000000,
            },
        )

    @parameterized.expand(_BACKENDS)
    def test_ids_are_ascending_whatever_the_directory_order(self, backend: str) -> None:
        """Thread and process IDs come back ascending even if created in reverse."""
        with tempfile.TemporaryDirectory() as root:
            for pid in (302, 301, 300):  # most filesystems list in creation order
                _write(root, f"{pid}/stat", _stat(pid, "p", ppid=1, pgid=300))
            for tid in (312, 311, 310):
                _write(root, f"300/task/{tid}/stat", _stat(tid, f"t{tid}", ppid=1))
            reader = _reader(backend, root)
            raw = reader.sample([300], True, False, [])
            pids = reader.list_pids()
        self.assertEqual(raw.thread_names, ["t310", "t311", "t312"])
        self.assertEqual(pids, [300, 301, 302])

    @parameterized.expand(_BACKENDS)
    def test_family_with_and_without_children_files(self, backend: str) -> None:
        """The `children` files and the ppid scan find the same family."""
        for children_files in (True, False):
            with tempfile.TemporaryDirectory() as root:
                _FakeProc(root, children_files=children_files)
                tracker = _FamilyTracker(100, _reader(backend, root))
                self.assertEqual(sorted(tracker.family()), [100, 101, 102])
                root_only = _FamilyTracker(100, _reader(backend, root), False)
                self.assertEqual(root_only.family(), [100])

    @parameterized.expand(_BACKENDS)
    def test_process_group_members(self, backend: str) -> None:
        """In process-group mode the members are the processes with that pgid."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=True)
            fake.add(300, 1, "grouped", threads={300: "g"}, pgid=100)
            fake.add(301, 1, "other group", threads={301: "o"}, pgid=7)
            tracker = _FamilyTracker(0, _reader(backend, root), pgid=100)
            # Every fixture process but 301 is in group 100; ancestry does not matter.
            self.assertEqual(sorted(tracker.family()), [100, 101, 102, 200, 300])

    @parameterized.expand(_BACKENDS)
    def test_private_memory_from_smaps_rollup(self, backend: str) -> None:
        """Private memory is read from `smaps_rollup` when it is requested."""
        with tempfile.TemporaryDirectory() as root:
            _FakeProc(root)
            _write(
                root,
                "100/smaps_rollup",
                "Rss: 9 kB\nPss: 8 kB\nPrivate_Clean: 3 kB\nPrivate_Dirty: 4 kB\n",
            )
            raw = _reader(backend, root).sample([100], False, True)
        p = dict(zip(_PROC_FIELDS, raw.procs[0], strict=True))
        self.assertEqual(
            (p["pss_kb"], p["private_clean_kb"], p["private_dirty_kb"], p["swap_kb"]),
            (8, 3, 4, -1),
        )
        self.assertEqual(raw.threads, [])

    @parameterized.expand(_BACKENDS)
    def test_cyclic_ppids_do_not_hang_the_walk(self, backend: str) -> None:
        """Reused PIDs can make the ppid map cyclic through the root; the walk still ends."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            fake.add(
                100, 102, "odd) name (x", threads={100: "main"}
            )  # 100 <- 101 <- 102
            tracker = _FamilyTracker(100, _reader(backend, root), discovery_interval=0)
            self.assertEqual(sorted(tracker.family()), [100, 101, 102])

    @parameterized.expand(_BACKENDS)
    def test_cached_ppid_is_reread_when_its_parent_leaves(self, backend: str) -> None:
        """A process whose cached parent exited is read again, so re-parenting is seen."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            fake.add(103, 200, "orphan", threads={103: "o"})
            tracker = _FamilyTracker(100, _reader(backend, root), discovery_interval=0)
            self.assertEqual(sorted(tracker.family()), [100, 101, 102])
            # 200 exits and 103 is re-parented to the root (a child subreaper).
            shutil.rmtree(os.path.join(root, "200"))
            fake.add(103, 100, "orphan", threads={103: "o"})
            self.assertEqual(sorted(tracker.family()), [100, 101, 102, 103])

    @parameterized.expand(_BACKENDS)
    def test_scan_finds_new_process_after_member_exits(self, backend: str) -> None:
        """An unreadable member triggers a rescan that finds its replacement."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            tracker = _FamilyTracker(
                100, _reader(backend, root), discovery_interval=1e9
            )
            self.assertEqual(sorted(tracker.family()), [100, 101, 102])
            fake.add(103, 100, "late", threads={103: "late"})
            # Within the discovery interval the family is reused...
            self.assertEqual(sorted(tracker.family()), [100, 101, 102])
            # ... until a member is reported missing.
            tracker.report_missing()
            self.assertEqual(sorted(tracker.family()), [100, 101, 102, 103])


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class CgroupTest(unittest.TestCase):
    def test_v2(self) -> None:
        """cgroup v2 files are located through `mountinfo` and parsed by key."""
        with tempfile.TemporaryDirectory() as root:
            mnt = os.path.join(root, "cg")
            _write(root, "self/cgroup", "0::/job/task\n")
            _write(
                root,
                "self/mountinfo",
                f"30 25 0:26 / {mnt} rw,nosuid shared:4 - cgroup2 cgroup2 rw,nsdelegate\n",
            )
            _write(
                mnt,
                "job/task/cpu.stat",
                "usage_usec 5000\nuser_usec 3000\nsystem_usec 2000\nnr_periods 10\n"
                "nr_throttled 4\nthrottled_usec 700\n",
            )
            _write(mnt, "job/task/memory.current", "123\n")
            _write(mnt, "job/task/memory.max", "max\n")
            _write(mnt, "job/task/memory.stat", "anon 100\nfile 20\n")
            _write(
                mnt,
                "job/task/cpu.pressure",
                "some avg10=1.50 avg60=0.10 avg300=0.00 total=900\n"
                "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
            )
            cg = _CgroupReader(root)
            r = cg.read()
        self.assertEqual((cg.version, cg.path), (2, "/job/task"))
        assert r is not None
        self.assertEqual(
            {
                k: r[k]
                for k in (
                    "cpu_usage_usec",
                    "nr_throttled",
                    "throttled_usec",
                    "memory_current",
                    "memory_max",
                    "memory_anon",
                    "oom_kill",
                )
            },
            {
                "cpu_usage_usec": 5000,
                "nr_throttled": 4,
                "throttled_usec": 700,
                "memory_current": 123,
                "memory_max": None,
                "memory_anon": 100,
                "oom_kill": None,
            },
        )
        psi = r["psi"]
        assert isinstance(psi, dict)
        self.assertEqual(psi["cpu"]["some_avg10"], 1.5)
        self.assertEqual(psi["cpu"]["some_total"], 900.0)
        # PSI disabled or unsupported: unavailable, not zero.
        self.assertIsNone(psi["memory"])

    def test_v1_with_namespaced_root(self) -> None:
        """cgroup v1 controllers are found under a namespaced mount root."""
        with tempfile.TemporaryDirectory() as root:
            cpu, mem = os.path.join(root, "cpu"), os.path.join(root, "mem")
            _write(
                root,
                "self/cgroup",
                "4:memory:/outer/job\n3:cpu,cpuacct:/outer/job\n1:name=systemd:/x\n",
            )
            _write(
                root,
                "self/mountinfo",
                f"40 25 0:30 /outer {cpu} rw - cgroup cgroup rw,cpu,cpuacct\n"
                f"41 25 0:31 / {mem} rw - cgroup cgroup rw,memory\n",
            )
            _write(
                cpu,
                "job/cpu.stat",
                "nr_periods 8\nnr_throttled 2\nthrottled_time 5000000\n",
            )
            _write(cpu, "job/cpuacct.usage", "9000000\n")
            _write(mem, "outer/job/memory.usage_in_bytes", "456\n")
            _write(mem, "outer/job/memory.stat", "rss 300\ncache 50\n")
            cg = _CgroupReader(root)
            r = cg.read()
        self.assertEqual(cg.version, 1)
        assert r is not None
        self.assertEqual(
            {
                k: r[k]
                for k in (
                    "cpu_usage_usec",
                    "nr_throttled",
                    "throttled_usec",
                    "memory_current",
                    "memory_anon",
                    "cpu_user_usec",
                )
            },
            {
                "cpu_usage_usec": 9000,
                "nr_throttled": 2,
                "throttled_usec": 5000,
                "memory_current": 456,
                "memory_anon": 300,
                "cpu_user_usec": None,
            },
        )

    def test_v2_without_mountinfo_uses_the_default_mount(self) -> None:
        """Without `mountinfo`, cgroup v2 falls back to the default mount."""
        with tempfile.TemporaryDirectory() as root:
            _write(root, "proc/self/cgroup", "0::/job\n")
            _write(root, "sys/fs/cgroup/job/memory.max", "4096\n")
            _write(root, "sys/fs/cgroup/job/memory.current", "1000\n")
            with mock.patch.object(cgroup, "_ROOT", root):
                loc = cgroup._locate_cgroup()
                headroom = cgroup._memory_headroom(loc)
        assert loc is not None
        self.assertEqual((loc.version, loc.path), (2, "/job"))
        self.assertEqual(headroom, 3096)

    def test_hybrid_prefers_v1_controllers(self) -> None:
        """On a hybrid host the v1 controllers are used."""
        with tempfile.TemporaryDirectory() as root:
            mem = os.path.join(root, "mem")
            _write(root, "self/cgroup", "4:memory:/job\n0::/job\n")
            _write(
                root,
                "self/mountinfo",
                f"41 25 0:31 / {mem} rw - cgroup cgroup rw,memory\n"
                f"30 25 0:26 / {root}/unified rw - cgroup2 cgroup2 rw\n",
            )
            loc = cgroup._locate_cgroup(root)
        assert loc is not None
        self.assertEqual(
            (loc.version, loc.dirs["memory"]), (1, os.path.join(mem, "job"))
        )
        # v1 limits are not used as headroom.
        self.assertIsNone(cgroup._memory_headroom(loc))

    def test_unlocatable(self) -> None:
        """No cgroup is reported when the process's cgroup cannot be located."""
        with tempfile.TemporaryDirectory() as root:
            cg = _CgroupReader(root)
        self.assertIsNone(cg.version)
        self.assertIsNone(cg.read())
        self.assertEqual(cg.files(), [])


@unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
class SamplerTest(unittest.TestCase):
    @parameterized.expand(_BACKENDS)
    def test_deltas_new_processes_and_units(self, backend: str) -> None:
        """Counters become interval deltas in seconds; new processes report totals."""
        clk = os.sysconf("SC_CLK_TCK")
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            s = _Sampler(
                100,
                backend="native" if backend == "native" else "python",
                proc_root=root,
                discovery_interval=0,
            )
            self.assertIsNone(s.sample())
            fake.add(
                100,
                1,
                "odd) name (x",
                threads={100: "main", 110: "spdl_worker_t1"},
                minflt=1500,
            )
            fake.add(
                101, 100, "worker", threads={101: "worker"}, starttime=99
            )  # PID reused
            fake.add(103, 100, "late", threads={103: "late"})
            stats = s.sample()
        assert stats is not None
        self.assertEqual(stats.backend, backend)
        by_pid = {p.pid: p for p in stats.processes}
        self.assertEqual(sorted(by_pid), [100, 101, 102, 103])
        main = by_pid[100]
        self.assertEqual(
            (main.name, main.new, main.minflt, main.majflt),
            ("odd) name (x", False, 500, 0),
        )
        self.assertEqual(
            (main.utime, main.rss, main.rss_anon, main.rss_shmem),
            (0.0, 1024 * 1024, 512 * 1024, None),
        )
        for pid in (101, 103):
            self.assertTrue(by_pid[pid].new)
            self.assertEqual(by_pid[pid].minflt, 1000)
            self.assertEqual(by_pid[pid].utime, 40 / clk)
        self.assertIsNone(stats.cgroup)
        self.assertEqual(stats.host_pressure, {"cpu": None, "memory": None, "io": None})
        groups = {(t.pid, t.name): t for t in stats.threads}
        self.assertEqual(groups[(100, "spdl_worker_t1")].minflt, 0)
        self.assertEqual(groups[(103, "late")].run_time, 1e-3)
        self.assertEqual(groups[(103, "late")].run_delay, 2e-3)

    @parameterized.expand(_BACKENDS)
    def test_summary_aggregates(self, backend: str) -> None:
        """`summary()` sums processes and merges thread groups by name."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            s = _Sampler(
                100,
                backend="native" if backend == "native" else "python",
                proc_root=root,
                discovery_interval=0,
            )
            s.sample()
            for pid, minflt in ((103, 300), (104, 700)):
                fake.add(
                    pid,
                    100,
                    f"w{pid}",
                    threads={pid: f"worker_{pid - 102}"},
                    minflt=minflt,
                )
            stats = s.sample()
        assert stats is not None
        summary = stats.summary(top_threads=2)
        json.dumps(summary)  # serializable
        # 100, 101 and 102 unchanged since the baseline; 103 and 104 new.
        self.assertEqual(summary["num_processes"], 5)
        self.assertEqual(summary["num_new_processes"], 2)
        self.assertEqual(summary["minflt"], 300 + 700)
        self.assertEqual(
            summary["minflt_per_process"], {"min": 0, "median": 150.0, "max": 700}
        )
        self.assertEqual(summary["rss_anon"], 5 * 512 * 1024)
        top = summary["top_threads"]
        assert isinstance(top, list)
        self.assertEqual(len(top), 2)
        # ``worker_1`` and ``worker_2`` merge into one group, the busiest.
        self.assertEqual((top[0]["name"], top[0]["num_threads"]), ("worker_", 2))

    @parameterized.expand(_BACKENDS)
    def test_exiting_thread_does_not_null_its_group(self, backend: str) -> None:
        """A thread that misses a counter is left out of that counter, not the group."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            fake.add(100, 1, "main", threads={100: "pool", 110: "pool"})
            s = _Sampler(100, backend=_backend(backend), proc_root=root)
            s.sample()
            # Thread 110 is exiting: its status and schedstat are gone.
            os.remove(os.path.join(root, "100/task/110/status"))
            os.remove(os.path.join(root, "100/task/110/schedstat"))
            stats = s.sample()
        assert stats is not None
        group = next(t for t in stats.threads if t.pid == 100 and t.name == "pool")
        self.assertEqual(group.num_threads, 2)
        self.assertEqual(group.voluntary_ctxt_switches, 0)  # from thread 100 only
        self.assertEqual(group.run_time, 0.0)
        self.assertEqual(group.minflt, 0)

    @parameterized.expand(_BACKENDS)
    def test_reused_leader_thread_gets_a_new_baseline(self, backend: str) -> None:
        """A reused PID's leader thread reports its own counters, not a negative delta."""
        with tempfile.TemporaryDirectory() as root:
            fake = _FakeProc(root, children_files=False)
            fake.add(100, 1, "main", threads={100: "main"}, thread_minflt=500)
            s = _Sampler(100, backend=_backend(backend), proc_root=root)
            s.sample()
            # PID 100 exits and is reused: the new leader starts later with fewer faults.
            fake.add(
                100, 1, "main", threads={100: "main"}, starttime=99, thread_minflt=20
            )
            stats = s.sample()
        assert stats is not None
        (group,) = [t for t in stats.threads if t.pid == 100 and t.name == "main"]
        self.assertEqual(group.minflt, 20)

    def test_native_matches_python_on_this_process(self) -> None:
        """The native and Python readers agree on this process."""
        if _NATIVE is None:
            self.skipTest("The native reader is not installed.")
        pid = os.getpid()
        py = _Reader(None, "/proc").sample([pid], True, False)
        nat = _Reader(_NATIVE, "/proc").sample([pid], True, False)
        stable = ("pid", "ppid", "pgid", "starttime")
        self.assertEqual(
            [
                dict(zip(_PROC_FIELDS, r, strict=True))[k]
                for r in py.procs
                for k in stable
            ],
            [
                dict(zip(_PROC_FIELDS, r, strict=True))[k]
                for r in nat.procs
                for k in stable
            ],
        )
        self.assertEqual(py.proc_names, nat.proc_names)


class ThreadNameTest(unittest.TestCase):
    def test_shorten_keeps_index(self) -> None:
        """Names over 15 bytes are shortened, keeping the trailing index."""
        self.assertEqual(_os_thread_name("spdl_worker_thread_12"), "spdl_worker_t12")
        self.assertEqual(_os_thread_name("spdl_event_loop_thread"), "spdl_event_loop")
        self.assertEqual(_os_thread_name("short_3"), "short_3")
        self.assertLessEqual(len(_os_thread_name("x" * 40 + "_123").encode()), 15)

    @unittest.skipUnless(sys.platform == "linux", "Requires Linux /proc filesystem")
    def test_sets_os_name(self) -> None:
        """The OS thread name follows the Python thread name."""
        result: list[str] = []

        def target() -> None:
            _set_os_thread_name()
            with open(f"/proc/self/task/{threading.get_native_id()}/comm") as f:
                result.append(f.read().strip())

        t = threading.Thread(target=target, name="spdl_test_thread_7")
        t.start()
        t.join()
        self.assertEqual(result, ["spdl_test_thre7"])
