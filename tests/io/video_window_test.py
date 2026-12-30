# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The default filter of video packets with a time window does not trim the
frames: the decoders drop the frames outside of the window. The frames and
the timestamps are the same as with the `trim` filter, and they are
converted with SPDL's kernel, as the frames of packets without a window."""

import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

# 30 frames at 25 fps (frame `k` at `0.04 * k` seconds), a key frame every 12
# frames, with B-frames.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=25 "
    "-frames:v 30 -g 12 -bf 2 -c:v libx264 -pix_fmt yuv420p sample.mp4"
)

# name -> window
_WINDOWS: dict[str, tuple[float, float]] = {
    # From the first frame to a frame time (frame 10 is out).
    "first_frame": (0.0, 0.4),
    # The start and the end are between frames, in the middle of GOPs.
    "mid_gop": (0.3, 0.9),
    # From a key frame time to the end of the video.
    "key_frame_to_end": (0.48, 1.2),
    # The last frame only.
    "last_frame": (1.16, 1.2),
    # Between two frames: no frame.
    "empty": (0.41, 0.43),
}

_SAMPLE: list[SrcInfo] = []


def _path() -> str:
    if not _SAMPLE:
        _SAMPLE.append(get_sample(_CMD))
    return _SAMPLE[0].path


def _trimmed(window: tuple[float, float]) -> tuple[list[float], Any]:
    """The timestamps and the frames of the filter that trims (the default
    of the earlier versions)."""
    frames = spdl.io.decode_packets(
        spdl.io.demux_video(_path(), timestamp=window),
        filter_desc=spdl.io.get_video_filter_desc(timestamp=window),
    )
    return list(frames.metadata.timestamps), frames


def _full() -> tuple[list[float], np.ndarray]:
    """The timestamps and the RGB of all the frames, without a window."""
    frames = spdl.io.decode_packets(spdl.io.demux_video(_path()))
    timestamps = list(frames.metadata.timestamps)
    return timestamps, spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _expected(window: tuple[float, float]) -> tuple[list[float], np.ndarray]:
    timestamps, rgb = _full()
    keep = [i for i, t in enumerate(timestamps) if window[0] <= t < window[1]]
    return [timestamps[i] for i in keep], rgb[keep]


class TestVideoWindow(unittest.TestCase):
    def test_default_filter_does_not_trim(self) -> None:
        """The default filter of windowed video packets only converts the
        pixel format."""
        packets = spdl.io.demux_video(_path(), timestamp=(0.3, 0.9))
        self.assertEqual(
            spdl.io.get_filter_desc(packets), spdl.io.get_video_filter_desc()
        )

    @parameterized.expand(list(_WINDOWS))
    def test_same_frames_as_trim(self, name: str) -> None:
        """The frames and the timestamps are those of the `trim` filter, and
        the RGB is that of the frames decoded without a window, for the eager
        decoding, `load_video` (fused) and `sample_decode_video`. (The
        streaming `Decoder` never trimmed the frames.)"""
        window = _WINDOWS[name]
        ref_ts, _ = _trimmed(window)
        timestamps, rgb = _expected(window)
        self.assertEqual(timestamps, ref_ts)

        frames = spdl.io.decode_packets(spdl.io.demux_video(_path(), timestamp=window))
        self.assertEqual(list(frames.metadata.timestamps), ref_ts)
        if not ref_ts:
            return
        np.testing.assert_array_equal(
            spdl.io.to_numpy(spdl.io.convert_frames(frames)), rgb, strict=True
        )
        sampled = spdl.io.sample_decode_video(
            spdl.io.demux_video(_path(), timestamp=window),
            sampling_config=spdl.io.AllFrames(),
        )
        self.assertEqual([f.metadata.timestamps[0] for f in sampled], ref_ts)

        # `load_video` runs fused (in one native call).
        buffer = spdl.io.load_video(_path(), timestamp=window)
        np.testing.assert_array_equal(spdl.io.to_numpy(buffer), rgb, strict=True)
