# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding 10-bit video to RGB24 into a buffer converts the frames with
SPDL's kernel, with interpolated 4:2:0 chroma rows. The output is close to
the filter graph's (swscale), which rounds the samples to 8 bits before its
matrix. With ``SPDL_YUV_TO_RGB_10BIT=0``, the output is the filter graph's."""

import multiprocessing
import os
import unittest
from unittest import mock

import numpy as np
import spdl.io
from numpy.typing import NDArray
from parameterized import parameterized
from spdl.io.utils import get_ffmpeg_versions

from ..fixture import FFMPEG_CLI, get_sample, RGB_ATOL_10BIT, SrcInfo

# name -> (encoder, pixel format, encoder options)
_CLIPS: dict[str, tuple[str, str, str]] = {
    "hevc_main10": (
        "libx265",
        "yuv420p10le",
        "-colorspace bt2020nc -color_primaries bt2020 -color_range tv "
        "-x265-params log-level=error",
    ),
    "h264_high10": ("libx264", "yuv420p10le", "-colorspace bt709 -color_range tv"),
    "h264_422_10bit": (
        "libx264",
        "yuv422p10le",
        "-colorspace bt709 -color_range pc",
    ),
    "hevc_444_10bit": (
        "libx265",
        "yuv444p10le",
        "-colorspace smpte170m -color_range tv -x265-params log-level=error",
    ),
}

# The samples, kept alive (their files are removed with them).
_SAMPLES: dict[str, SrcInfo] = {}


def _sample(name: str) -> str:
    """The path of the sample. Skips the test if the encoder writes another
    pixel format: an encoder that does not support the format (for example,
    an 8-bit build of libx265) falls back to an 8-bit format."""
    codec, pix_fmt, extra = _CLIPS[name]
    if name not in _SAMPLES:
        _SAMPLES[name] = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            "-i testsrc2=size=320x240:rate=25 -frames:v 10 "
            f"-c:v {codec} -pix_fmt {pix_fmt} {extra} sample.mp4"
        )
    path = _SAMPLES[name].path
    actual = spdl.io.Demuxer(path).video_codec.pix_fmt
    if actual != pix_fmt:
        raise unittest.SkipTest(f"{codec} encoded {actual}, not {pix_fmt}.")
    return path


def _filter_graph(path: str) -> NDArray[np.uint8]:
    """The frames converted by the filter graph."""
    frames = spdl.io.decode_packets(
        spdl.io.demux_video(path), filter_desc=spdl.io.get_video_filter_desc()
    )
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _filter_graph_is_bicubic() -> bool:
    """The scale filter of FFmpeg 5 and later (libavfilter 8) uses the bicubic
    filter of swscale, which the kernel follows for the chroma rows of 10-bit
    4:2:0 frames. The scale filter of FFmpeg 4 uses the bilinear filter, whose
    values differ from the kernel's by more than 100 at the edges of colors."""
    return get_ffmpeg_versions()["libavfilter"][0] >= 8


def _load(path: str, queue: "multiprocessing.Queue[NDArray[np.uint8]]") -> None:
    queue.put(spdl.io.to_numpy(spdl.io.load_video(path)))


class TestTenBitRgb(unittest.TestCase):
    @parameterized.expand(list(_CLIPS))
    def test_close_to_the_filter_graph(self, name: str) -> None:
        """The kernel's output is within 13 of the filter graph's, and within
        1.5 on average: the filter graph rounds the samples to 8 bits before
        its matrix, which moves its values by about 1."""
        if _CLIPS[name][1] == "yuv420p10le" and not _filter_graph_is_bicubic():
            self.skipTest("The scale filter of FFmpeg 4 is bilinear.")
        path = _sample(name)
        hyp = spdl.io.to_numpy(spdl.io.load_video(path)).astype(np.int32)
        ref = _filter_graph(path).astype(np.int32)
        self.assertEqual(hyp.shape, ref.shape)
        diff = np.abs(hyp - ref)
        self.assertLessEqual(int(diff.max()), RGB_ATOL_10BIT)
        self.assertLessEqual(float(diff.mean()), 1.5)

    def test_off_switch(self) -> None:
        """With ``SPDL_YUV_TO_RGB_10BIT=0`` (read once per process), the
        output is the filter graph's."""
        path = _sample("h264_high10")
        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[NDArray[np.uint8]] = ctx.Queue()
        with mock.patch.dict(os.environ, {"SPDL_YUV_TO_RGB_10BIT": "0"}):
            process = ctx.Process(target=_load, args=(path, queue))
            process.start()
        hyp = queue.get(timeout=120)
        process.join(timeout=120)
        self.assertEqual(process.exitcode, 0)
        np.testing.assert_array_equal(hyp, _filter_graph(path), strict=True)
