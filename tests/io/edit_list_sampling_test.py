# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sample decoding of MP4 files whose edit list makes leading packets
decode-only (decoded as references, but not displayed)."""

import subprocess
import unittest
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _sampling

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_WIDTH, _HEIGHT = 64, 48
_RGB24 = "format=pix_fmts=rgb24"

# The cut starts between keyframes, so the packets from the keyframe before
# the cut to the cut are decode-only.
_ENCODERS = {
    "h264": "-c:v libx264 -bf 2",
    "hevc": "-c:v libx265 -x265-params log-level=error",
}


def _cut_clip(test: unittest.TestCase, codec: str) -> SrcInfo:
    """5 seconds at 25 fps with keyframes every 30 frames, cut at 1.3 seconds
    with stream copy. Skips the test if this FFmpeg cannot encode HEVC."""
    cmd = (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
        f"-i testsrc2=size={_WIDTH}x{_HEIGHT}:rate=25 -frames:v 125 -g 30 "
        f"-pix_fmt yuv420p {_ENCODERS[codec]} full.mp4 && "
        f"{FFMPEG_CLI} -hide_banner -y -ss 1.3 -i full.mp4 -c copy cut.mp4 && "
        "rm full.mp4"
    )
    try:
        return get_sample(cmd)
    except subprocess.CalledProcessError as e:
        if codec == "h264":
            raise
        test.skipTest(f"This FFmpeg cannot encode the {codec} clip: {e}")
        raise AssertionError("unreachable") from e


def _num_displayed_frames(path: str) -> int:
    """The number of frames that the FFmpeg CLI outputs."""
    # `-fps_mode` is FFmpeg 5.1 and later; `-vsync` is the older option.
    for option in ("-fps_mode", "-vsync"):
        args = f"{option} passthrough -f rawvideo -pix_fmt gray -".split()
        result = subprocess.run(
            [FFMPEG_CLI, "-hide_banner", "-loglevel", "error", "-i", path, *args],
            capture_output=True,
        )
        if result.returncode == 0:
            return len(result.stdout) // (_WIDTH * _HEIGHT)
    result.check_returncode()
    raise AssertionError("unreachable")


def _config(threads: int) -> spdl.io.DecodeConfig:
    return spdl.io.decode_config(decoder_options={"threads": str(threads)})


def _to_numpy(frames: Any) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


def _configs() -> list[Any]:
    return [
        spdl.io.AllFrames(),
        [0, 1, 2, 3, 40, 40, 91],
        spdl.io.IndexSampling([0, 5, 30, 60]),
        spdl.io.ClipSampling(3, 8, seed=0),
        spdl.io.ClipSampling(2, 4, step=3, policy="regular"),
        spdl.io.AllFrames(frame_rate=10),
        spdl.io.AllFrames(frame_rate=10, frame_selection="nearest"),
        spdl.io.IndexSampling([0, 3, 10], frame_rate=10),
        spdl.io.AllFrames(start=0.5, end=2.0),
        spdl.io.TimestampSampling([0.0, 1.0, 2.5]),
    ]


class EditListSamplingTest(unittest.TestCase):
    def _check(self, codec: str, threads: int) -> None:
        src = _cut_clip(self, codec)
        full = spdl.io.decode_packets(spdl.io.demux_video(src.path), filter_desc=_RGB24)
        timestamps = list(full.metadata.timestamps)
        ref = _to_numpy(full)
        num_displayed = _num_displayed_frames(src.path)
        self.assertEqual(len(ref), num_displayed)
        self.assertGreaterEqual(min(timestamps), 0.0)

        packets = spdl.io.demux_video(src.path)
        self.assertGreater(len(packets), num_displayed)
        self.assertEqual(
            _sampling._resolve_sampling(packets, spdl.io.AllFrames()),
            list(range(num_displayed)),
        )

        for config in _configs():

            def run(path: str, config: Any = config) -> Any:
                frames = spdl.io.sample_decode_video(
                    spdl.io.demux_video(path),
                    sampling_config=config,
                    decode_config=_config(threads),
                    filter_desc=_RGB24,
                )
                # `convert_frames` consumes the frames.
                pts = [f.metadata.timestamps[0] for f in frames]
                return _to_numpy(frames), pts

            with self.subTest(config=config):
                indices = _sampling._resolve_sampling(packets, config)
                frames, pts = run(src.path)
                np.testing.assert_array_equal(frames, ref[indices])
                self.assertEqual(pts, [timestamps[i] for i in indices])
                fused, _ = spdl.io.fuse(run)(src.path)
                np.testing.assert_array_equal(fused, frames)

    @parameterized.expand(
        [(codec, threads) for codec in _ENCODERS for threads in (1, 0)]
    )
    def test_index_sampling(self, codec: str, threads: int) -> None:
        """Index-based selections (indices, clips, frame rates, trims) of the
        displayed frames give the frames of decoding all the packets, eager
        and fused, with 1 and automatic decoder threads. The decode-only
        packets are not frames of the timeline."""
        self._check(codec, threads)

    def test_time_window(self) -> None:
        """With a time window that includes the decode-only packets, the
        timeline is the displayed frames of the window."""
        src = _cut_clip(self, "h264")
        full = spdl.io.decode_packets(spdl.io.demux_video(src.path), filter_desc=_RGB24)
        keep = [i for i, t in enumerate(full.metadata.timestamps) if t < 1.0]
        ref = _to_numpy(full)[keep]
        packets = spdl.io.demux_video(src.path, timestamp=(-1.0, 1.0))
        self.assertEqual(
            _sampling._resolve_sampling(packets, spdl.io.AllFrames()),
            list(range(len(keep))),
        )
        for config in ([0, 1, 2, len(keep) - 1], spdl.io.AllFrames()):
            with self.subTest(config=config):
                indices = _sampling._resolve_sampling(packets, config)
                frames = spdl.io.sample_decode_video(
                    packets.clone(), sampling_config=config, filter_desc=_RGB24
                )
                np.testing.assert_array_equal(_to_numpy(frames), ref[indices])
