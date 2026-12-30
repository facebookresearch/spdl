# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding 10-bit video to RGB24 converts the frames with SPDL's kernel,
with bilinear chroma by default. With ``SPDL_YUV_TO_RGB_10BIT=0``, the output
is the filter graph's."""

import multiprocessing
import os
import unittest
from unittest import mock

import numpy as np
import spdl.io
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import bilinear_rgb, FFMPEG_CLI, get_sample, load_ref_video, SrcInfo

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
    """The frames converted by the filter graph. (The ``null`` filter keeps
    the filter graph: a pixel format conversion alone takes the kernel.)"""
    frames = spdl.io.decode_packets(
        spdl.io.demux_video(path), filter_desc="format=pix_fmts=rgb24,null"
    )
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


# name -> (log2 of the chroma height, columns cosited, kr, kb, full range). The
# encoders write no chroma location: the decoders take H.273's default (the
# columns cosited and the rows centered) for 4:2:0 and H.264.
_TAGS: dict[str, tuple[int, bool, float, float, bool]] = {
    "hevc_main10": (1, True, 0.2627, 0.0593, False),
    "h264_high10": (1, True, 0.2126, 0.0722, False),
    "h264_422_10bit": (0, True, 0.2126, 0.0722, True),
}


def _load(path: str, queue: "multiprocessing.Queue[NDArray[np.uint8]]") -> None:
    queue.put(spdl.io.to_numpy(spdl.io.load_video(path)))


class TestTenBitRgb(unittest.TestCase):
    @parameterized.expand(list(_TAGS))
    def test_bilinear_follows_the_definition(self, name: str) -> None:
        """By default, the output is within 1 of the bilinear chroma of the
        decoded planes at the stream's chroma location, converted with the
        stream's matrix and range in floating point."""
        path = _sample(name)
        log2_chroma_h, h_cosited, kr, kb, full_range = _TAGS[name]
        hyp = spdl.io.to_numpy(spdl.io.load_video(path)).astype(np.int32)
        n, h, w, _ = hyp.shape
        ch = h >> log2_chroma_h
        # The decoded planes of each frame, one after another.
        raw = load_ref_video(path, (n, -1), filter_desc=None, dtype=np.uint16)
        sizes = [h * w, ch * w // 2, ch * w // 2]
        shapes = [(h, w), (ch, w // 2), (ch, w // 2)]
        for i in range(n):
            parts = np.split(raw[i], np.cumsum(sizes)[:2])
            ref = bilinear_rgb(
                [
                    part.reshape(shape)
                    for part, shape in zip(parts, shapes, strict=True)
                ],
                log2_chroma_h,
                h_cosited,
                False,
                kr,
                kb,
                full_range,
                10,
            )
            diff = np.abs(hyp[i] - ref.astype(np.int32))
            self.assertLessEqual(int(diff.max()), 1)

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
