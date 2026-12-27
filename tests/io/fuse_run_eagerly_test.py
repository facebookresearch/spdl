# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A cached fused function with ``run_eagerly_if`` runs the calls whose first
source the check accepts without fusion, and the other calls as before,
including on the fast path of a call with only a source as bytes."""

import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _fuse

from ..fixture import FFMPEG_CLI, get_sample


def _jpeg() -> bytes:
    # fmt: off
    cmd = f"""
    {FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=48x32 \
        -frames:v 1 -update 1 sample.jpg
    """
    # fmt: on
    sample = get_sample(cmd)
    return Path(sample.path).read_bytes()


def _load(src: bytes) -> spdl.io.CPUBuffer:
    packets = spdl.io.demux_image(src)
    return spdl.io.convert_frames(spdl.io.decode_packets(packets))


def _check(result: bool, seen: list[object]) -> Callable[[object], bool]:
    """A check that returns ``result`` and records the sources it sees."""

    def check(src: object) -> bool:
        seen.append(src)
        return result

    return check


class RunEagerlyIfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _jpeg()
        cls.ref = spdl.io.to_numpy(_load(cls.data)).copy()

    def _fused(self, check: Callable[[object], bool]) -> Callable[..., object]:
        return _fuse._cached(_load, sources=("src",), run_eagerly_if=check)

    def _run(self, fn: Callable[..., object], **kwargs: object) -> np.ndarray:
        out = fn(**kwargs) if kwargs else fn(self.data)
        assert isinstance(out, spdl.io.CPUBuffer)
        return spdl.io.to_numpy(out)

    def test_accepted_source_runs_eagerly(self) -> None:
        """A call whose source the check accepts runs no fused program."""
        seen: list[object] = []
        fused = self._fused(_check(True, seen))
        with mock.patch.object(
            _fuse._Program, "run", autospec=True, side_effect=AssertionError
        ) as run:
            for _ in range(3):
                np.testing.assert_array_equal(self._run(fused), self.ref)
            np.testing.assert_array_equal(self._run(fused, src=self.data), self.ref)
        self.assertEqual(run.call_count, 0)
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            self.assertEqual(seen, [self.data] * 4)

    def test_rejected_source_keeps_the_fast_path(self) -> None:
        """A call whose source the check rejects runs the fused program, and
        the calls after the first ones take the fast path."""
        seen: list[object] = []
        fused = self._fused(_check(False, seen))
        for _ in range(2):
            np.testing.assert_array_equal(self._run(fused), self.ref)
        with mock.patch.object(_fuse, "_flatten_args", wraps=_fuse._flatten_args) as m:
            for _ in range(3):
                np.testing.assert_array_equal(self._run(fused), self.ref)
        self.assertEqual(m.call_count, 0)
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            self.assertEqual(len(seen), 5)
