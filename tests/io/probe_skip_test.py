# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Skipping the stream-info probe for H.264 in MP4 and MOV does not change the output.

The library reads ``SPDL_SKIP_H264_PROBE`` once per process, so the reference
run with the probe (``SPDL_SKIP_H264_PROBE=0``) is in a subprocess.
"""

import multiprocessing
import os
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_ENV = "SPDL_SKIP_H264_PROBE"
_SRC = "-f lavfi -i testsrc2=duration=2:size=96x64:rate=25"
_X264 = "-c:v libx264 -pix_fmt yuv420p"


def _props(codec: object) -> dict[str, str]:
    ret = {}
    for name in dir(codec):
        if not name.startswith("_") and not callable(value := getattr(codec, name)):
            ret[name] = repr(value)
    return ret


def _to_numpy(frames: spdl.io.AudioFrames | spdl.io.VideoFrames) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _decode(path: str) -> dict[str, Any]:
    packets = spdl.io.demux_video(path)
    codec = packets.codec
    assert codec is not None
    rgb24 = spdl.io.get_video_filter_desc(pix_fmt="rgb24")
    ret: dict[str, Any] = {
        "codec": _props(codec),
        "timestamps": packets.get_timestamps(),
        "rgb": spdl.io.to_numpy(spdl.io.load_video(path, filter_desc=rgb24)),
        "sampled": [
            spdl.io.to_numpy(spdl.io.convert_frames(f))
            for f in spdl.io.sample_decode_video(
                spdl.io.demux_video(path), [0, 25], filter_desc=rgb24
            )
        ],
    }
    if codec.pix_fmt in ("yuv420p", "yuvj420p", "yuv444p"):
        ret["native"] = _to_numpy(spdl.io.decode_packets(packets, filter_desc=None))
    demuxer = spdl.io.Demuxer(path)
    demuxer.demux_video((0.0, 0.5))
    if demuxer.has_audio():
        # Audio after video on one demuxer runs the probe after a read.
        audio = demuxer.demux_audio((0.0, 1.0))
        ret["audio_codec"] = _props(audio.codec)
        ret["audio"] = _to_numpy(spdl.io.decode_packets(audio))
        ret["audio_only"] = _to_numpy(spdl.io.decode_packets(spdl.io.demux_audio(path)))
        # Audio after reading all the video.
        demuxer = spdl.io.Demuxer(path)
        demuxer.demux_video()
        audio = demuxer.demux_audio((0.0, 1.0))
        ret["audio_after_eof_codec"] = _props(audio.codec)
        ret["audio_after_eof"] = _to_numpy(spdl.io.decode_packets(audio))
    return ret


def _decode_with_probe(
    path: str, queue: "multiprocessing.Queue[dict[str, Any]]"
) -> None:
    os.environ[_ENV] = "0"
    queue.put(_decode(path))


_ARRAYS = ("native", "rgb", "audio", "audio_only", "audio_after_eof")


class ProbeSkipTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("h264_mp4", f"{_SRC} {_X264} sample.mp4"),
            (
                "h264_mp4_audio",
                f"{_SRC} -f lavfi -i sine=duration=2 {_X264} -c:a aac -shortest sample.mp4",
            ),
            (
                "h264_mp4_full_range",
                f"{_SRC} -c:v libx264 -pix_fmt yuvj420p sample.mp4",
            ),
            (
                "h264_mp4_cropped",
                "-f lavfi -i testsrc2=duration=2:size=96x60:rate=25 "
                f"{_X264} sample.mp4",
            ),
            ("h264_mp4_sar", f"{_SRC} -vf setsar=4/3 {_X264} sample.mp4"),
            ("h264_mp4_10bit", f"{_SRC} -c:v libx264 -pix_fmt yuv420p10le sample.mp4"),
            (
                "h264_mp4_in_band_parameter_sets",
                f"{_SRC} {_X264} -x264-params repeat-headers=1 sample.mp4",
            ),
            (
                "h264_mp4_interlaced",
                f"{_SRC} {_X264} -flags +ildct+ilme sample.mp4",
            ),
            (
                "h264_mov_444_tagged",
                f"{_SRC} -c:v libx264 -pix_fmt yuv444p -colorspace bt709 "
                "-color_primaries bt709 -color_trc bt709 sample.mov",
            ),
            ("h264_mkv", f"{_SRC} {_X264} sample.mkv"),
            ("mpeg4_mp4", f"{_SRC} -c:v mpeg4 sample.mp4"),
        ]
    )
    def test_same_output(self, _: str, args: str) -> None:
        """Codec properties, timestamps and frames are the same as with the probe."""
        if os.environ.get(_ENV):
            self.skipTest(f"{_ENV} is set in the test process.")
        sample = get_sample(f"{FFMPEG_CLI} -hide_banner -y {args}")

        ctx = multiprocessing.get_context("spawn")
        queue: multiprocessing.Queue[dict[str, Any]] = ctx.Queue()
        proc = ctx.Process(target=_decode_with_probe, args=(sample.path, queue))
        proc.start()
        ref = queue.get(timeout=60)
        proc.join(timeout=60)
        hyp = _decode(sample.path)

        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(hyp.keys(), ref.keys())
        for key, value in ref.items():
            if key in _ARRAYS:
                np.testing.assert_array_equal(hyp[key], value, strict=True)
            elif key == "sampled":
                for h, r in zip(hyp[key], value, strict=True):
                    np.testing.assert_array_equal(h, r, strict=True)
            else:
                self.assertEqual(hyp[key], value, key)
