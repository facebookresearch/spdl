# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The image functions decode the first frame of an input that has more
than one frame."""

import unittest

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample

_SRC = "-f lavfi -i testsrc2=size=48x32:rate=5"


def _native(frames: spdl.io.ImageFrames | spdl.io.VideoFrames) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


class MultiFrameImageTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("two_jpeg_images", "-f mjpeg two.jpg", None),
            ("animated_png", "-f apng a.png", None),
            # The frames are BGRA, which `convert_frames` does not take.
            ("animated_gif", "a.gif", "rgb24"),
        ]
    )
    def test_first_frame(self, _: str, output: str, pix_fmt: str | None) -> None:
        """The image functions give the first frame, from bytes and from a
        file."""
        filter_desc = (
            spdl.io.get_video_filter_desc(pix_fmt=pix_fmt) if pix_fmt else None
        )
        sample = get_sample(f"{FFMPEG_CLI} -hide_banner -y {_SRC} -frames:v 3 {output}")
        with open(sample.path, "rb") as f:
            data = f.read()
        video = spdl.io.decode_packets(
            spdl.io.demux_video(sample.path), filter_desc=filter_desc
        )
        ref = _native(video)[0]

        for src in (data, sample.path):
            with self.subTest(src=type(src).__name__):
                frames = spdl.io.decode_packets(
                    spdl.io.demux_image(src), filter_desc=filter_desc
                )
                np.testing.assert_array_equal(_native(frames), ref, strict=True)
                rgb = spdl.io.to_numpy(spdl.io.load_image(src))
                self.assertEqual(rgb.shape, (32, 48, 3))

    def test_two_jpeg_images(self) -> None:
        """Two JPEG images in one buffer give the first image."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y {_SRC} -frames:v 2 -f mjpeg two.mjpeg"
        )
        with open(sample.path, "rb") as f:
            data = f.read()
        first = data[: data.index(b"\xff\xd9") + 2]
        self.assertLess(len(first), len(data))
        np.testing.assert_array_equal(
            spdl.io.to_numpy(spdl.io.load_image(data)),
            spdl.io.to_numpy(spdl.io.load_image(first)),
            strict=True,
        )
