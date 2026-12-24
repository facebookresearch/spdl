# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`load_image` decodes still WebP images with libwebp.

The library reads ``SPDL_USE_LIBWEBP`` once per process, so the reference
run with FFmpeg (``SPDL_USE_LIBWEBP=0``) is in a subprocess.
"""

import concurrent.futures
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _webp

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_USE_LIBWEBP"
_SRC = "-f lavfi -i testsrc2=size=97x63 -frames:v 1"
_ALPHA = "-vf format=rgba,colorchannelmixer=aa=0.5"
_CASES = {
    "lossless": f"{_SRC} -c:v libwebp -lossless 1 sample.webp",
    "lossy": f"{_SRC} -c:v libwebp -quality 90 sample.webp",
    "lossless_alpha": f"{_SRC} {_ALPHA} -c:v libwebp -lossless 1 sample.webp",
    "lossy_alpha": f"{_SRC} {_ALPHA} -c:v libwebp -quality 90 sample.webp",
}


def _has_libwebp_encoder() -> bool:
    out = subprocess.run(
        [FFMPEG_CLI, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return any(line.split()[1:2] == ["libwebp"] for line in out.splitlines())


def _load(data: bytes) -> tuple[np.ndarray, bool]:
    """The RGB24 output, and whether libwebp decoded it (no metadata)."""
    buffer = spdl.io.load_image(data)
    return spdl.io.to_numpy(buffer), buffer.metadata is None


def _load_with_ffmpeg(data: bytes, queue: "multiprocessing.Queue[Any]") -> None:
    os.environ[_ENV] = "0"
    queue.put(_load(data))


def _reference(data: bytes) -> tuple[np.ndarray, bool]:
    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue[Any] = ctx.Queue()
    proc = ctx.Process(target=_load_with_ffmpeg, args=(data, queue))
    proc.start()
    ret = queue.get(timeout=60)
    proc.join(timeout=60)
    assert proc.exitcode == 0
    return ret


class LibwebpTest(unittest.TestCase):
    def setUp(self) -> None:
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        if _webp._get_ext() is None:
            self.skipTest("SPDL is built without libwebp.")
        if not _has_libwebp_encoder():
            self.skipTest("FFmpeg has no libwebp encoder.")

    def _sample(self, name: str) -> bytes:
        sample = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_CASES[name]}")
        with open(sample.path, "rb") as f:
            return f.read()

    @parameterized.expand([("lossless",), ("lossless_alpha",)])
    def test_lossless_same_as_ffmpeg(self, name: str) -> None:
        """libwebp decodes lossless images to the same RGB24 values as FFmpeg."""
        data = self._sample(name)
        hyp, by_libwebp = _load(data)
        ref, ref_by_libwebp = _reference(data)
        self.assertTrue(by_libwebp)
        self.assertFalse(ref_by_libwebp)
        np.testing.assert_array_equal(hyp, ref, strict=True)

    @parameterized.expand([("lossy",), ("lossy_alpha",)])
    def test_lossy_close_to_ffmpeg(self, name: str) -> None:
        """libwebp decodes lossy images to RGB24 values close to FFmpeg's."""
        data = self._sample(name)
        hyp, by_libwebp = _load(data)
        ref, _ = _reference(data)
        self.assertTrue(by_libwebp)
        self.assertEqual(hyp.shape, ref.shape)
        self.assertEqual(hyp.dtype, ref.dtype)
        # The two decoders upsample the chroma differently, which changes the
        # values near the sharp color edges of the test pattern.
        diff = np.abs(hyp.astype(np.int16) - ref.astype(np.int16))
        self.assertLess(diff.mean(), 10)

    def test_sources(self) -> None:
        """Bytes, memoryviews, NumPy arrays and `.webp` paths take libwebp;
        other paths take FFmpeg."""
        data = self._sample("lossless")
        ref, _ = _load(data)
        array = np.frombuffer(data, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            webp_path = os.path.join(d, "a.WebP")
            other_path = os.path.join(d, "a.img")
            for p in (webp_path, other_path):
                with open(p, "wb") as f:
                    f.write(data)
            sources: list[tuple[Any, bool]] = [
                (memoryview(data), True),
                (bytearray(data), True),
                (array, True),
                (webp_path, True),
                (other_path, False),
            ]
            for src, by_libwebp in sources:
                with self.subTest(src=type(src).__name__):
                    buffer = spdl.io.load_image(src)
                    self.assertEqual(buffer.metadata is None, by_libwebp)
                    np.testing.assert_array_equal(spdl.io.to_numpy(buffer), ref)

    def test_other_arguments_take_ffmpeg(self) -> None:
        """A filter or a demux configuration makes FFmpeg decode the image."""
        data = self._sample("lossless")
        rgb24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
        cases: list[dict[str, Any]] = [
            {"filter_desc": rgb24},
            {"demux_config": spdl.io.demux_config()},
            {"decode_config": spdl.io.decode_config()},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=list(kwargs)):
                buffer = spdl.io.load_image(data, **kwargs)
                self.assertIsNotNone(buffer.metadata)

    def test_storage(self) -> None:
        """The output is written into the given storage."""
        data = self._sample("lossless")
        ref, _ = _load(data)
        out = np.zeros(ref.size + 7, dtype=np.uint8)
        buffer = spdl.io.load_image(data, storage=memoryview(out))
        self.assertIsNone(buffer.metadata)
        np.testing.assert_array_equal(out[: ref.size].reshape(ref.shape), ref)
        with self.assertRaises(ValueError):
            spdl.io.load_image(data, storage=memoryview(out[: ref.size - 1]))

    def test_threads(self) -> None:
        """Calls from many threads give the same output."""
        data = self._sample("lossy")
        ref, _ = _load(data)
        with concurrent.futures.ThreadPoolExecutor(16) as ex:
            for hyp, _ in ex.map(_load, [data] * 64):
                np.testing.assert_array_equal(hyp, ref)

    def test_animated_and_invalid_take_ffmpeg(self) -> None:
        """Animated images and data that libwebp rejects go to FFmpeg."""
        if shutil.which(FFMPEG_CLI) is None and not os.path.exists(FFMPEG_CLI):
            self.skipTest("FFmpeg CLI is not available.")
        data = self._sample("lossless")
        self.assertIsNone(_webp.load_webp(data[:-8], None))
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=96x64 "
            "-frames:v 3 -c:v libwebp_anim -loop 0 sample.webp"
        )
        with open(sample.path, "rb") as f:
            self.assertIsNone(_webp.load_webp(f.read(), None))
