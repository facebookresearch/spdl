# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A fused call with only a source, as bytes (``load_image(data)``), runs its
program without the lock and the cache once the program is known. The output
and the errors are those of the general path."""

import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _fuse

from ..fixture import FFMPEG_CLI, get_sample


def _jpeg(size: str) -> bytes:
    # fmt: off
    cmd = f"""
    {FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size={size} \
        -frames:v 1 -update 1 sample.jpg
    """
    # fmt: on
    sample = get_sample(cmd)
    return Path(sample.path).read_bytes()


def _error(fn: Callable[[], object]) -> str:
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return "no error"


class FuseSingleSourceTest(unittest.TestCase):
    def setUp(self) -> None:
        _fuse._clear_caches()
        self.images = [_jpeg("48x32"), _jpeg("33x17")]
        # The output without the cache: the first call of the structure.
        self.refs = []
        for data in self.images:
            _fuse._clear_caches()
            self.refs.append(spdl.io.to_numpy(spdl.io.load_image(data)).copy())
        _fuse._clear_caches()

    def test_same_output(self) -> None:
        """The calls after the first one skip the general path and give the
        same output."""
        with mock.patch.object(
            _fuse._Program, "prepare", autospec=True, side_effect=lambda *_: None
        ) as prepare:
            for _ in range(3):
                for data, ref in zip(self.images, self.refs):
                    out = spdl.io.to_numpy(spdl.io.load_image(data))
                    np.testing.assert_array_equal(out, ref)
        # Only the first call after the trace takes the general path.
        self.assertLessEqual(prepare.call_count, 1)

    def test_same_error(self) -> None:
        """A broken image raises the error of the general path."""
        spdl.io.load_image(self.images[0])
        spdl.io.load_image(self.images[0])
        broken = self.images[0][: len(self.images[0]) // 3]
        # pyrefly: ignore [missing-attribute]
        expected = _error(lambda: spdl.io.load_image.__wrapped__(broken))
        for _ in range(2):
            self.assertEqual(_error(lambda: spdl.io.load_image(broken)), expected)

    def test_cleared_cache(self) -> None:
        """Clearing the caches drops the program, and the calls still work."""
        for _ in range(2):
            spdl.io.load_image(self.images[0])
        _fuse._clear_caches()
        for _ in range(2):
            out = spdl.io.to_numpy(spdl.io.load_image(self.images[0]))
            np.testing.assert_array_equal(out, self.refs[0])
