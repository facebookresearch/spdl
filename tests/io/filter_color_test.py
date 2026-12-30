# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding keeps the color matrix and range of tagged video: converting
10-bit frames to 8-bit YUV or to RGB gives FFmpeg's conversion with the
stream's matrix and range."""

import subprocess
import unittest

import numpy as np
import spdl.io
import spdl.io.utils
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_WIDTH, _HEIGHT = 320, 240

# name -> (scale filter matrix, scale filter range, encoder tags)
_CLIPS: dict[str, tuple[str, str, str]] = {
    "bt2020_limited": (
        "bt2020",
        "tv",
        "-colorspace bt2020nc -color_primaries bt2020 -color_range tv",
    ),
    "bt709_limited": ("bt709", "tv", "-colorspace bt709 -color_range tv"),
    "bt601_full": ("bt601", "pc", "-colorspace smpte170m -color_range pc"),
}


def _encode(matrix: str, range_: str, tags: str) -> SrcInfo:
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
        f"-i testsrc2=size={_WIDTH}x{_HEIGHT}:rate=10 -frames:v 5 "
        f"-vf scale=out_color_matrix={matrix}:out_range={range_},"
        f"format=yuv420p10le {tags} "
        "-c:v libx265 -x265-params log-level=error sample.mp4"
    )


def _ffmpeg(path: str, filter_desc: str) -> NDArray[np.uint8]:
    """The raw output of the FFmpeg CLI."""
    cmd = [FFMPEG_CLI, "-hide_banner", "-loglevel", "error", "-i", path]
    cmd += ["-vf", filter_desc, "-f", "rawvideo", "pipe:"]
    return np.frombuffer(
        subprocess.run(cmd, check=True, capture_output=True).stdout, np.uint8
    )


def _decode(path: str, filter_desc: str) -> NDArray[np.uint8]:
    frames = spdl.io.decode_packets(spdl.io.demux_video(path), filter_desc=filter_desc)
    return spdl.io.to_numpy(spdl.io.convert_frames(frames)).reshape(-1)


# The ``buffer`` filter has ``colorspace`` and ``range`` options from
# libavfilter 9.16.100 (FFmpeg 7.0). Before that, the colors of these
# conversions are FFmpeg's own defaults, which the fix does not change.
_HAS_BUFFER_COLOR = spdl.io.utils.get_ffmpeg_versions()["libavfilter"] >= (9, 16, 100)


@unittest.skipUnless(_HAS_BUFFER_COLOR, "The buffer filter has no color options.")
class TestDecodingKeepsColors(unittest.TestCase):
    @parameterized.expand(list(_CLIPS))
    def test_yuv420p(self, name: str) -> None:
        """10-bit to 8-bit YUV keeps the matrix and range."""
        matrix, range_, tags = _CLIPS[name]
        src = _encode(matrix, range_, tags)
        keep = (
            f"scale=in_color_matrix={matrix}:out_color_matrix={matrix}:"
            f"in_range={range_}:out_range={range_},format=yuv420p"
        )
        np.testing.assert_array_equal(
            _decode(src.path, "format=pix_fmts=yuv420p"), _ffmpeg(src.path, keep)
        )

    @parameterized.expand(list(_CLIPS))
    def test_rgb24(self, name: str) -> None:
        """10-bit YUV to RGB uses the stream's matrix and range."""
        matrix, range_, tags = _CLIPS[name]
        src = _encode(matrix, range_, tags)
        explicit = f"scale=in_color_matrix={matrix}:in_range={range_},format=rgb24"
        # The `null` filter keeps the filter graph (a pixel format conversion
        # alone takes SPDL's kernel).
        np.testing.assert_array_equal(
            _decode(src.path, "format=pix_fmts=rgb24,null"),
            _ffmpeg(src.path, explicit),
        )


class TestBufferDesc(unittest.TestCase):
    def test_color_options(self) -> None:
        """The ``buffer`` filter carries the codec's tags (FFmpeg 7.0 and
        later), and omits them when the pixel format is overridden."""
        src = _encode(*_CLIPS["bt2020_limited"])
        codec = spdl.io.demux_video(src.path).codec
        assert codec is not None
        desc = spdl.io.get_buffer_desc(codec)
        if _HAS_BUFFER_COLOR:
            self.assertTrue(desc.endswith(":colorspace=9:range=1"), desc)
        else:
            self.assertNotIn("colorspace", desc)
        self.assertNotIn("colorspace", spdl.io.get_buffer_desc(codec, pix_fmt="rgb24"))
