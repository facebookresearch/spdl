# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from unittest import mock

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _composite

from ..fixture import FFMPEG_CLI, get_sample


def _sample(codec: str):  # pyre-ignore[3]
    # H.264 with a B-pyramid has non-reference and reference B-frames.
    extra = "-bf 3 -x264-params b-pyramid=normal" if codec == "libx264" else "-bf 2"
    cmd = (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10 "
        f"-frames:v 60 -g 30 -c:v {codec} -pix_fmt yuv420p {extra} sample.mp4"
    )
    return get_sample(cmd)


def _full(path: str, window, config, filter_desc: str) -> np.ndarray:
    packets = spdl.io.demux_video(path, timestamp=window)
    frames = spdl.io.decode_packets(
        packets, filter_desc=filter_desc, decode_config=config
    )
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _sampled(path: str, window, config, filter_desc, indices) -> np.ndarray:
    packets = spdl.io.demux_video(path, timestamp=window)
    frames = spdl.io.sample_decode_video(
        packets, indices, decode_config=config, filter_desc=filter_desc
    )
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


class TestSampleDecodeSkipsPictures(unittest.TestCase):
    """`sample_decode_video` skips the pictures that are neither selected nor
    referenced, and outputs the same frames as a full decoding (testsrc2
    frames all differ)."""

    @parameterized.expand(
        [
            ("libx264", "format=pix_fmts=rgb24"),
            ("libx264", "format=pix_fmts=nv12"),
            ("libx264", "scale=w=32:h=24,format=pix_fmts=rgb24"),
            ("mpeg4", "format=pix_fmts=rgb24"),
        ]
    )
    def test_selected_frames_match_full_decoding(
        self, codec: str, filter_desc: str
    ) -> None:
        sample = _sample(codec)
        for window in (None, (1.05, 4.45)):
            for threads in (1, 4):
                config = spdl.io.decode_config(
                    decoder_options={"threads": str(threads)}
                )
                full = _full(sample.path, window, config, filter_desc)
                for indices in ([0], [1, 2, 9], list(range(0, len(full), 4))):
                    with self.subTest(window=window, threads=threads, indices=indices):
                        actual = _sampled(
                            sample.path, window, config, filter_desc, indices
                        )
                        np.testing.assert_array_equal(actual, full[indices])

    def test_without_filter(self) -> None:
        """Without a filter, the frames keep the decoder's pixel format."""
        sample = _sample("libx264")
        packets = spdl.io.demux_video(sample.path)
        full = spdl.io.decode_packets(packets, filter_desc=None)
        indices = [3, 17, 31, 58]
        packets = spdl.io.demux_video(sample.path)
        frames = spdl.io.sample_decode_video(packets, indices, filter_desc=None)
        np.testing.assert_array_equal(
            spdl.io.to_numpy(spdl.io.convert_frames(frames)),
            spdl.io.to_numpy(spdl.io.convert_frames(full[indices])),
        )

    def test_same_output_when_disabled(self) -> None:
        """The output is the same with sample decoding optimizations disabled."""
        sample = _sample("libx264")
        indices = [0, 7, 29, 30, 44]
        enabled = _sampled(sample.path, None, None, "format=pix_fmts=rgb24", indices)
        with mock.patch.object(_composite, "_SAMPLE_DECODE_ENABLED", False):
            disabled = _sampled(
                sample.path, None, None, "format=pix_fmts=rgb24", indices
            )
        np.testing.assert_array_equal(enabled, disabled)
