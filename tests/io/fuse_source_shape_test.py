# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A fused function keeps the argument structure of a call whose arguments are
all sources or storages (``load_image(data, storage=buffer)``). The next
calls of the same structure give the same output and raise the same errors as
the first call, which takes the general path."""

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


def _error(fn: Callable[[], object]) -> str:
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return "no error"


class FuseSourceShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _jpeg()
        cls.ref = spdl.io.to_numpy(spdl.io.load_image(cls.data)).copy()

    def test_same_output(self) -> None:
        """Repeated calls with a storage give the output of a call without it."""
        buf = np.empty(self.ref.nbytes + 7, np.uint8)
        for _ in range(3):
            buf[:] = 0
            out = spdl.io.to_numpy(
                spdl.io.load_image(self.data, storage=memoryview(buf))
            )
            np.testing.assert_array_equal(out, self.ref)

    def test_flattened_once(self) -> None:
        """The arguments of a structure are flattened only on the first call."""
        buf = memoryview(np.empty(self.ref.nbytes, np.uint8))
        flatten = _fuse._flatten_args
        with mock.patch.object(_fuse, "_flatten_args", wraps=flatten) as m:
            # A keyword the other tests do not use, so the structure is new.
            spdl.io.load_image(src=self.data, storage=buf)
            spdl.io.load_image(src=self.data, storage=buf)
            spdl.io.load_image(src=self.data, storage=buf)
        if _fuse._gil_enabled():  # Without the GIL, fused functions run eagerly.
            self.assertEqual(m.call_count, 1)

    def test_bytearray_source(self) -> None:
        """A source of another type is another structure."""
        buf = np.empty(self.ref.nbytes, np.uint8)
        for src in [self.data, bytearray(self.data), memoryview(self.data)] * 2:
            # pyrefly: ignore [no-matching-overload]
            out = spdl.io.to_numpy(spdl.io.load_image(src, storage=memoryview(buf)))
            np.testing.assert_array_equal(out, self.ref)

    def test_same_errors(self) -> None:
        """Repeated calls raise the error of the first call."""
        mem = bytearray(self.data) + bytearray(self.ref.nbytes)
        cases = {
            "overlap": lambda: spdl.io.load_image(
                memoryview(mem)[: len(self.data)], storage=memoryview(mem)
            ),
            "read-only": lambda: spdl.io.load_image(
                self.data, storage=memoryview(bytes(self.ref.nbytes))
            ),
            "too small": lambda: spdl.io.load_image(
                self.data, storage=memoryview(bytearray(self.ref.nbytes - 1))
            ),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                first = _error(fn)
                self.assertNotEqual(first, "no error")
                for _ in range(2):
                    self.assertEqual(_error(fn), first)
