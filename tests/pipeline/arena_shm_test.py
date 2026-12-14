# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import errno
import os
import subprocess
import sys
import tempfile
import unittest
from multiprocessing import shared_memory
from unittest.mock import patch

from spdl.pipeline import SharedMemoryRingBuffer
from spdl.pipeline._arena import _shm


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


class _Statvfs:
    f_frsize = 4096
    f_blocks = 1024  # 4 MiB total.
    f_bavail = 256  # 1 MiB free.


@unittest.skipUnless(sys.platform == "linux", "Uses Linux /proc and /dev/shm")
class ArenaShmTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        for target, value in [("_SHM_DIR", self.dir), ("_swept_pid", 0)]:
            patcher = patch.object(_shm, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ns = _shm._namespace()
        self.me = f"spdl_{self.ns}_{os.getpid()}_{_shm._start_time()}"

    def _segment(self, name: str) -> str:
        with open(os.path.join(self.dir, name), "wb") as f:
            f.write(b"x")
        return name

    def _dead(self) -> str:
        return self._segment(f"spdl_{self.ns}_{_dead_pid()}_0_00000000")

    def test_create_names_segment_with_pid(self) -> None:
        buf = SharedMemoryRingBuffer(capacity=4096)
        self.addCleanup(buf.unlink)
        self.addCleanup(buf.close)
        self.assertRegex(buf.name, rf"^{self.me}_[0-9a-f]{{8}}$")

    def test_sweep_removes_only_stale_own_segments(self) -> None:
        dead = self._dead()
        live = self._segment(f"{self.me}_00000000")
        # The creator had this pid but another start time.
        reused = self._segment(f"spdl_{self.ns}_{os.getpid()}_1_00000000")
        other_ns = self._segment(f"spdl_1_{_dead_pid()}_0_00000000")
        others = [self._segment(n) for n in ["psm_0123abcd", "spdl_x", "sem.mp-1"]]

        _shm._check_space(1)

        remaining = os.listdir(self.dir)
        self.assertNotIn(dead, remaining)
        self.assertNotIn(reused, remaining)
        self.assertCountEqual(remaining, [live, other_ns, *others])

    def test_sweep_keeps_other_users_segments(self) -> None:
        dead = self._dead()
        with patch.object(_shm.os, "getuid", return_value=os.getuid() + 1):
            _shm._check_space(1)
        self.assertEqual(os.listdir(self.dir), [dead])

    def test_sweep_runs_once_per_process(self) -> None:
        _shm._check_space(1)
        dead = self._dead()
        _shm._check_space(1)
        self.assertEqual(os.listdir(self.dir), [dead])

    def test_sweep_runs_again_when_space_is_short(self) -> None:
        _shm._check_space(1)
        self._dead()
        with (
            patch.object(_shm.os, "statvfs", return_value=_Statvfs()),
            self.assertRaises(OSError),
        ):
            _shm._check_space(2 * 2**20)
        self.assertEqual(os.listdir(self.dir), [])

    def _assert_no_space_message(self, error: OSError, requested: str) -> None:
        self.assertEqual(error.errno, errno.ENOSPC)
        message = str(error)
        self.assertIn(self.dir, message)
        self.assertIn(f"new {requested} MiB SPDL arena", message)
        self.assertIn("1.0 MiB free of 4.0 MiB", message)
        self.assertIn("1 SPDL segments of running processes", message)
        self.assertIn("1 of exited processes", message)

    def test_check_space_reports_usage(self) -> None:
        self._segment(f"{self.me}_00000000")
        with (
            patch.object(_shm.os, "getuid", return_value=os.getuid() + 1),
            patch.object(_shm.os, "statvfs", return_value=_Statvfs()),
        ):
            self._dead()
            with self.assertRaises(OSError) as context:
                _shm._check_space(2 * 2**20)
        self._assert_no_space_message(context.exception, "2.0")

    def test_create_reports_enospc(self) -> None:
        self._segment(f"{self.me}_00000000")
        self._dead()
        with (
            patch.object(_shm.os, "statvfs", return_value=_Statvfs()),
            patch.object(
                shared_memory,
                "SharedMemory",
                side_effect=OSError(errno.ENOSPC, "No space left on device"),
            ),
            self.assertRaises(OSError) as context,
        ):
            _shm._create(2**19)
        self._assert_no_space_message(context.exception, "0.5")
