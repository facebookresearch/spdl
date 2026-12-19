# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`storage=` of `load_video`, `load_audio`, `load_image` and
`load_image_batch`."""

import unittest
from typing import Any
from unittest import mock

import numpy as np
import spdl.io
from spdl.io import _composite, _fuse

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_VIDEO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=25 "
    "-frames:v 20 -c:v libx264 -pix_fmt yuv420p sample.mp4"
)
_AUDIO = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=sample_rate=16000 -t 1 "
    "-ac 2 sample.wav"
)
_IMAGE = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=40x30 "
    "-frames:v 1 sample.png"
)

_SAMPLES: dict[str, SrcInfo] = {}


def _sample(cmd: str) -> str:
    if cmd not in _SAMPLES:
        _SAMPLES[cmd] = get_sample(cmd)
    return _SAMPLES[cmd].path


def _assert_too_small(
    test: unittest.TestCase, fn: Any, needed: int, available: int
) -> None:
    """``fn`` raises ``ValueError`` (exactly) with the bytes of the output and
    of the storage."""
    with test.assertRaises(ValueError) as cm:
        fn()
    test.assertIs(type(cm.exception), ValueError)
    test.assertEqual(
        str(cm.exception),
        f"storage is too small: the output needs {needed} bytes, "
        f"but storage has {available} bytes",
    )


def _array(buffer: Any) -> np.ndarray:
    return spdl.io.to_numpy(buffer)


def _address(buffer: Any) -> int:
    return _array(buffer).__array_interface__["data"][0]


_LOADERS: dict[str, Any] = {
    "video": lambda storage=None: spdl.io.load_video(_sample(_VIDEO), storage=storage),
    "audio": lambda storage=None: spdl.io.load_audio(_sample(_AUDIO), storage=storage),
    "image": lambda storage=None: spdl.io.load_image(_sample(_IMAGE), storage=storage),
}


class _LoaderTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # The loading functions cache programs across calls.
        _fuse._clear_caches()
        self.addCleanup(_fuse._clear_caches)


class LoadStorageTest(_LoaderTestCase):
    def test_load(self) -> None:
        """`load_video`, `load_audio` and `load_image`, eager and fused, write
        into a `memoryview` and a `CPUStorage`, with the same result as without
        a storage. The bytes after the buffer do not change."""
        for name, load in _LOADERS.items():
            ref = _array(load())
            for fused in (False, True):
                fn = spdl.io.fuse(load) if fused else load
                with self.subTest(name=name, fused=fused, kind="memoryview"):
                    region = np.full(ref.nbytes + 100, 7, dtype=np.uint8)
                    buffer = fn(memoryview(region))
                    self.assertEqual(
                        _address(buffer), region.__array_interface__["data"][0]
                    )
                    np.testing.assert_array_equal(_array(buffer), ref, strict=True)
                    self.assertTrue(np.all(region[ref.nbytes :] == 7))
                with self.subTest(name=name, fused=fused, kind="CPUStorage"):
                    storage = spdl.io.cpu_storage(ref.nbytes, pin_memory=False)
                    buffer = fn(storage)
                    np.testing.assert_array_equal(_array(buffer), ref, strict=True)

    def test_too_small(self) -> None:
        """A too small storage raises `ValueError` with the bytes of the output
        and of the storage, eager and fused."""
        for name, load in _LOADERS.items():
            nbytes = _array(load()).nbytes
            for fused in (False, True):
                fn = spdl.io.fuse(load) if fused else load
                with self.subTest(name=name, fused=fused):
                    _assert_too_small(
                        self,
                        lambda fn=fn, n=nbytes: fn(memoryview(bytearray(n - 1))),
                        nbytes,
                        nbytes - 1,
                    )


class LoadImageBatchStorageTest(_LoaderTestCase):
    def test_slot(self) -> None:
        """A batch into a slot of a larger array: the same result as without a
        storage, and the other slots do not change."""
        srcs = [_sample(_IMAGE)] * 3
        ref = _array(spdl.io.load_image_batch(srcs, width=32, height=24))
        batches = np.zeros((2, *ref.shape), dtype=np.uint8)
        buffer = spdl.io.load_image_batch(
            srcs, width=32, height=24, storage=memoryview(batches[1])
        )
        np.testing.assert_array_equal(batches[1], ref, strict=True)
        self.assertEqual(_address(buffer), batches[1].__array_interface__["data"][0])
        self.assertTrue(np.all(batches[0] == 0))

    def test_size_check_before_decoding(self) -> None:
        """When the arguments give the size of the buffer, a too small storage of
        either kind raises before decoding."""
        srcs = [_sample(_IMAGE)] * 3
        needed = 3 * 32 * 24 * 3
        storages = {
            "memoryview": memoryview(bytearray(needed - 1)),
            "CPUStorage": spdl.io.cpu_storage(needed - 1, pin_memory=False),
        }
        for kind, storage in storages.items():
            with (
                self.subTest(kind=kind),
                mock.patch.object(_composite, "_decode") as decode,
            ):
                _assert_too_small(
                    self,
                    lambda storage=storage: spdl.io.load_image_batch(
                        srcs, width=32, height=24, storage=storage
                    ),
                    needed,
                    needed - 1,
                )
            decode.assert_not_called()

    def test_not_strict(self) -> None:
        """With `strict=False` and an image that fails, the buffer has the other
        images, and the rest of the region does not change."""
        srcs = [_sample(_IMAGE), b"not an image", _sample(_IMAGE)]
        frame_bytes = 32 * 24 * 3
        region = np.full(3 * frame_bytes, 9, dtype=np.uint8)
        buffer = spdl.io.load_image_batch(
            srcs, width=32, height=24, storage=memoryview(region), strict=False
        )
        ref = _array(
            spdl.io.load_image_batch([_sample(_IMAGE)] * 2, width=32, height=24)
        )
        np.testing.assert_array_equal(_array(buffer), ref, strict=True)
        self.assertTrue(np.all(region[2 * frame_bytes :] == 9))

    def test_layouts(self) -> None:
        """The documented layout of each pixel format, in a region of the exact
        size."""
        src = _sample(_IMAGE)
        w, h = 32, 24
        layouts: dict[str, tuple[tuple[int, ...], np.dtype]] = {
            "rgb24": ((1, h, w, 3), np.dtype(np.uint8)),
            "rgba": ((1, h, w, 4), np.dtype(np.uint8)),
            "gray": ((1, h, w, 1), np.dtype(np.uint8)),
            "gray16le": ((1, 1, h, w), np.dtype(np.uint16)),
            "gray16be": ((1, 1, h, w), np.dtype(np.uint16)),
            "yuv444p": ((1, 3, h, w), np.dtype(np.uint8)),
            "yuv420p": ((1, 1, h + h // 2, w), np.dtype(np.uint8)),
            "nv12": ((1, 1, h + h // 2, w), np.dtype(np.uint8)),
            "yuv422p": ((1, 1, 2 * h, w), np.dtype(np.uint8)),
        }
        self.assertEqual(sorted(layouts), sorted(_composite._BYTES_PER_PIXEL))
        for pix_fmt, (shape, dtype) in layouts.items():
            with self.subTest(pix_fmt=pix_fmt):
                nbytes = int(np.prod(shape)) * dtype.itemsize
                self.assertEqual(_composite._frame_bytes(w, h, pix_fmt), nbytes)
                buffer = spdl.io.load_image_batch(
                    [src],
                    width=w,
                    height=h,
                    pix_fmt=pix_fmt,
                    storage=memoryview(bytearray(nbytes)),
                )
                array = _array(buffer)
                self.assertEqual(array.shape, shape)
                self.assertEqual(array.dtype, dtype)
