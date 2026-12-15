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
from spdl.io import _core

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
        packets, sampling_config=indices, decode_config=config, filter_desc=filter_desc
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
        frames = spdl.io.sample_decode_video(
            packets, sampling_config=indices, filter_desc=None
        )
        np.testing.assert_array_equal(
            spdl.io.to_numpy(spdl.io.convert_frames(frames)),
            spdl.io.to_numpy(spdl.io.convert_frames(full[indices])),
        )

    def test_same_output_when_disabled(self) -> None:
        """The output is the same with sample decoding optimizations disabled."""
        sample = _sample("libx264")
        indices = [0, 7, 29, 30, 44]
        enabled = _sampled(sample.path, None, None, "format=pix_fmts=rgb24", indices)
        with mock.patch.object(_core, "_SAMPLE_DECODE_ENABLED", False):
            disabled = _sampled(
                sample.path, None, None, "format=pix_fmts=rgb24", indices
            )
        np.testing.assert_array_equal(enabled, disabled)


_SRC = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10"
_GOP_CLIPS: dict[str, str] = {
    # Open GOPs: the keyframes after the first are non-IDR I frames with a
    # recovery point, which the following B-frames reference across.
    "h264_open_gop": (
        f"{_SRC} -frames:v 300 -c:v libx264 -pix_fmt yuv420p -bf 3 -g 60 "
        "-sc_threshold 0 -x264-params open_gop=1 sample.mp4"
    ),
    # Open GOPs (the libx265 default): CRA keyframes followed by RASL
    # pictures, which are presented before the CRA and reference the previous
    # GOP.
    "hevc_open_gop": (
        f"{_SRC} -frames:v 300 -c:v libx265 -pix_fmt yuv420p "
        "-x265-params log-level=error:keyint=60:min-keyint=60:scenecut=0 sample.mp4"
    ),
    # Two H.264 streams (IDR every 30 frames) joined in MPEG-TS, which keeps
    # the parameter sets in band: the second one changes the picture parameter
    # set.
    "h264_parameter_change": (
        f"{_SRC} -frames:v 90 -c:v libx264 -pix_fmt yuv420p -bf 3 -g 30 -crf 18 "
        "-x264-params repeat-headers=1 a.ts && "
        f"{_SRC} -frames:v 90 -c:v libx264 -pix_fmt yuv420p -bf 3 -g 30 -crf 35 "
        "-x264-params repeat-headers=1:weightp=0 b.ts && "
        "printf 'file a.ts\\nfile b.ts\\n' > list.txt && "
        f"{FFMPEG_CLI} -hide_banner -y -f concat -i list.txt -c copy sample.ts && "
        "rm a.ts b.ts list.txt"
    ),
}


class TestSampleDecodeGroups(unittest.TestCase):
    """`sample_decode_video` outputs the same frames as a full decoding when
    the selected frames are leading pictures (presented before a keyframe,
    decoded after it), right after keyframes, or across a parameter-set
    change, with one decoder reset between the groups (1 thread) or groups
    decoded in parallel (2, 4 or automatic threads), with and without the
    sample decoding optimizations."""

    @parameterized.expand(list(_GOP_CLIPS))
    def test_selected_frames_match_full_decoding(self, name: str) -> None:
        sample = get_sample(_GOP_CLIPS[name])
        full = _full(sample.path, None, None, "format=pix_fmts=rgb24")
        keyframes = (90,) if name == "h264_parameter_change" else (120, 240)
        cases = {
            "leading": [k - 2 for k in keyframes],
            "around_keyframes": [i for k in keyframes for i in range(k - 3, k + 2)],
            "after_keyframes": [i for k in keyframes for i in (k, k + 1)],
            "sparse": [7, 100, len(full) - 2],
            # Dense: decoded in one pass rather than group by group.
            "every_other": list(range(0, len(full), 2)),
        }
        for threads in (1, 2, 4, 0):
            config = spdl.io.decode_config(decoder_options={"threads": str(threads)})
            for enabled in (True, False):
                for case, indices in cases.items():
                    with (
                        self.subTest(threads=threads, enabled=enabled, case=case),
                        mock.patch.object(_core, "_SAMPLE_DECODE_ENABLED", enabled),
                    ):
                        actual = _sampled(
                            sample.path, None, config, "format=pix_fmts=rgb24", indices
                        )
                        np.testing.assert_array_equal(actual, full[indices])


class TestSampleDecodeTimestamps(unittest.TestCase):
    """`sample_decode_video` selects the frame displayed at each time, and
    accepts repeated indices."""

    def test_timestamps(self) -> None:
        sample = _sample("libx264")  # 60 frames at 10 fps
        full = _full(sample.path, None, None, "format=pix_fmts=rgb24")
        for times, indices in (
            ([0.0, 0.1, 5.9], [0, 1, 59]),
            ([0.05, 2.99, 3.01], [0, 29, 30]),
            ([1.0, 1.04, 1.04, 5.95], [10, 10, 10, 59]),
        ):
            with self.subTest(times=times):
                frames = spdl.io.sample_decode_video(
                    spdl.io.demux_video(sample.path),
                    sampling_config=spdl.io.TimestampSampling(times),
                    filter_desc="format=pix_fmts=rgb24",
                )
                np.testing.assert_array_equal(
                    spdl.io.to_numpy(spdl.io.convert_frames(frames)), full[indices]
                )

    def test_repeated_indices(self) -> None:
        sample = _sample("libx264")
        indices = [3, 3, 17, 31, 31, 31]
        actual = _sampled(sample.path, None, None, "format=pix_fmts=rgb24", indices)
        full = _full(sample.path, None, None, "format=pix_fmts=rgb24")
        np.testing.assert_array_equal(actual, full[indices])

    def test_errors(self) -> None:
        sample = _sample("libx264")
        cases: list[tuple[type[Exception], list[float]]] = [
            (IndexError, [-0.1]),
            (IndexError, [6.0]),
            (ValueError, [2.0, 1.0]),
        ]
        for error, times in cases:
            with self.subTest(times=times), self.assertRaises(error):
                spdl.io.sample_decode_video(
                    spdl.io.demux_video(sample.path),
                    sampling_config=spdl.io.TimestampSampling(times),
                )
