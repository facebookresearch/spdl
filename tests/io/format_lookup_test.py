# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The demuxer of an explicit format and the decoder of a codec are the
same for any order of calls and in any thread."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import spdl.io

from ..fixture import FFMPEG_CLI, get_sample

_SRC = "-f lavfi -i testsrc2=size=96x64 -frames:v 1"


class FormatLookupTest(unittest.TestCase):
    # Format name -> (encoded image, codec name).
    data: dict[str, tuple[bytes, str]]

    @classmethod
    def setUpClass(cls) -> None:
        jpeg = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} sample.jpg")
        png = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} sample.png")
        bmp = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} sample.bmp")
        cls.data = {
            "jpeg_pipe": (Path(jpeg.path).read_bytes(), "mjpeg"),
            "png_pipe": (Path(png.path).read_bytes(), "png"),
            "bmp_pipe": (Path(bmp.path).read_bytes(), "bmp"),
        }

    def _load(self, fmt: str) -> tuple[str, str, tuple[int, ...]]:
        data, _ = self.data[fmt]
        packets = spdl.io.demux_image(
            data, demux_config=spdl.io.demux_config(format=fmt)
        )
        codec = packets.codec
        assert codec is not None
        buffer = spdl.io.load_image(data, demux_config=spdl.io.demux_config(format=fmt))
        return fmt, codec.name, tuple(spdl.io.to_numpy(buffer).shape)

    def test_alternating_formats(self) -> None:
        """Formats in turn, and an unknown format in between, give the codec of
        each format."""
        for fmt in ["jpeg_pipe", "png_pipe", "jpeg_pipe", "bmp_pipe", "png_pipe"]:
            with self.subTest(fmt=fmt):
                self.assertEqual(self._load(fmt), (fmt, self.data[fmt][1], (64, 96, 3)))
            with self.assertRaisesRegex(RuntimeError, "Unsupported device/format"):
                spdl.io.demux_image(
                    self.data[fmt][0],
                    demux_config=spdl.io.demux_config(format="no_such_format"),
                )

    def test_threads(self) -> None:
        """Threads that open different formats get the codec of each format."""
        fmts = ["jpeg_pipe", "png_pipe", "bmp_pipe"] * 20
        with ThreadPoolExecutor(8) as executor:
            results = list(executor.map(self._load, fmts))
        for fmt, result in zip(fmts, results, strict=True):
            self.assertEqual(result, (fmt, self.data[fmt][1], (64, 96, 3)))
