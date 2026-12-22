# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`repr` and `str` of frames and packets that hold no frame or packet do not
raise."""

import unittest

import spdl.io

from ..fixture import FFMPEG_CLI, get_sample

# A window after the end of the 1-second input selects no packet.
_AFTER_END = (10.0, 11.0)


def _empty_image_frames(path: str) -> spdl.io.ImageFrames:
    # The first 20 bytes of a JPEG image decode to no frame.
    with open(path, "rb") as f:
        data = f.read(20)
    return spdl.io.decode_packets(spdl.io.demux_image(data), filter_desc=None)


class EmptyFramesReprTest(unittest.TestCase):
    def test_image(self) -> None:
        """Empty image frames show that they hold no frame."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48 "
            "-frames:v 1 sample.jpg"
        )
        frames = _empty_image_frames(sample.path)

        self.assertEqual(repr(frames), "ImageFrames<num_frames=0>")
        self.assertEqual(str(frames), "ImageFrames<num_frames=0>")

    def test_video(self) -> None:
        """Empty video frames and packets have a summary with no frame."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=duration=1 "
            "-c:v libx264 sample.mp4"
        )
        packets = spdl.io.demux_video(sample.path, timestamp=_AFTER_END)
        frames = spdl.io.decode_packets(packets.clone())

        self.assertEqual(len(packets), 0)
        self.assertIn("VideoPackets<", repr(packets))
        self.assertEqual(len(frames), 0)
        self.assertIn("VideoFrames<num_frames=0,", repr(frames))
        self.assertEqual(str(frames), repr(frames))

    def test_audio(self) -> None:
        """Empty audio frames and packets have a summary with no frame."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=duration=1 sample.wav"
        )
        packets = spdl.io.demux_audio(sample.path, timestamp=_AFTER_END)
        frames = spdl.io.decode_packets(packets.clone())

        self.assertEqual(len(packets), 0)
        self.assertIn("AudioPackets<", repr(packets))
        self.assertEqual(len(frames), 0)
        self.assertIn("AudioFrames<num_frames=0,", repr(frames))
        self.assertEqual(str(frames), repr(frames))
