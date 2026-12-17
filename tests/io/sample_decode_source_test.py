# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sample decoding that reads only the decoded groups: demuxing for sampling
reads only the metadata of the packets (MP4 and MOV with a complete index),
and sample decoding reads only the payloads of the groups that it decodes.
Fused `sample_decode_video(demux_video(src))` uses it. The frames must be the
same as sample decoding of all the packets, and other sources must use the
full demux."""

import subprocess
import sys
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from typing import Any

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _fuse
from spdl.io.lib import _libspdl
from spdl.io.utils import get_ffmpeg_versions

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

_SRC = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10"
_H264 = f"{_SRC} -frames:v 200 -c:v libx264 -pix_fmt yuv420p -bf 3 -g 50"
_CLIPS: dict[str, str] = {
    # B-pyramid (reference and non-reference B-frames), an edit list for the
    # B-frame delay, and scene-cut I frames.
    "h264": f"{_H264} -x264-params b-pyramid=normal sample.mp4",
    # Open GOPs: non-IDR I frames with a recovery point.
    "h264_open_gop": f"{_H264} -sc_threshold 0 -x264-params open_gop=1 sample.mp4",
    # Open GOPs: CRA keyframes followed by RASL pictures.
    "hevc_open_gop": (
        f"{_SRC} -frames:v 200 -c:v libx265 -pix_fmt yuv420p "
        "-x265-params log-level=error:keyint=50:min-keyint=50:scenecut=0 "
        "-tag:v hvc1 sample.mp4"
    ),
    "vp9": (
        f"{_SRC} -frames:v 200 -c:v libvpx-vp9 -deadline realtime -g 50 "
        "-pix_fmt yuv420p sample.mp4"
    ),
    # Variable frame rate: the frame times jump after 60 and 120 frames.
    "h264_vfr": (
        f"{_SRC} -frames:v 200 -vf setpts='(N+gte(N\\,60)*1.5+gte(N\\,120)*0.5)"
        "/(10*TB)' -fps_mode vfr -c:v libx264 -pix_fmt yuv420p -bf 2 -g 40 "
        "sample.mp4"
    ),
}

# An edit list that starts the presentation after a keyframe: the packets
# before the start are only for decoding.
_EDIT_LIST = (
    f"{_H264} full.mp4 && {FFMPEG_CLI} -hide_banner -y -ss 7.3 -i full.mp4 "
    "-c copy sample.mp4 && rm full.mp4"
)

# The sources that are demuxed in full.
_FULL_DEMUX: dict[str, str] = {
    "mpegts": f"{_H264} sample.ts",
    "matroska": f"{_H264} sample.mkv",
    "fragmented_mp4": f"{_H264} -movflags frag_keyframe+empty_moov sample.mp4",
}


def _get_clip(test: unittest.TestCase, cmd: str, name: str) -> SrcInfo:
    # `-fps_mode` is FFmpeg 5.1 and later; `-vsync` is the older option.
    cmds = [cmd, cmd.replace("-fps_mode ", "-vsync ")] if "-fps_mode " in cmd else [cmd]
    error = None
    for c in cmds:
        try:
            return get_sample(c)
        except subprocess.CalledProcessError as e:
            error = e
    if name.startswith("h264"):
        raise AssertionError(f"Failed to encode the {name} clip: {error}")
    test.skipTest(f"This FFmpeg cannot encode {name}: {error}")
    raise AssertionError("unreachable")


_CONFIGS: list[tuple[str, object]] = [
    ("first", spdl.io.IndexSampling([0])),
    ("late", spdl.io.IndexSampling([119])),
    ("sparse", spdl.io.IndexSampling([3, 51, 97, 98, 120])),
    ("unsorted", spdl.io.IndexSampling([110, 2, 110, 77])),
    ("dense", spdl.io.IndexSampling(list(range(10, 120, 3)))),
    ("timestamps", spdl.io.TimestampSampling([0.05, 4.33, 12.0, 7.7])),
    ("clips", spdl.io.ClipSampling(4, 8, step=2, seed=7)),
    ("clips_regular", spdl.io.ClipSampling(3, 5, policy="regular")),
    ("all", spdl.io.AllFrames()),
    ("all_rate", spdl.io.AllFrames(frame_rate=Fraction(15, 4))),
    (
        "all_rate_nearest",
        spdl.io.AllFrames(frame_rate=7, frame_selection="nearest"),
    ),
    ("all_trim", spdl.io.AllFrames(start=3.0, end=9.5)),
    ("indices_rate_trim", spdl.io.IndexSampling([0, 4, 9], frame_rate=2, start=5)),
    ("timestamps_rate", spdl.io.TimestampSampling([1.0, 6.2], frame_rate=4)),
]


_FILTER = "format=pix_fmts=rgb24"


def _decode(
    packets: spdl.io.VideoPackets, config: object, threads: int = 1
) -> tuple[np.ndarray, list[float]]:
    frames = spdl.io.sample_decode_video(
        packets,
        sampling_config=config,  # pyrefly: ignore[bad-argument-type]
        decode_config=spdl.io.decode_config(decoder_options={"threads": str(threads)}),
        filter_desc=_FILTER,
    )
    timestamps = [f.metadata.timestamps[0] for f in frames]
    return spdl.io.to_numpy(spdl.io.convert_frames(frames)), timestamps


_AV_PKT_FLAG_KEY = 1
_AV_PKT_FLAG_DISCARD = 4


def _metadata(
    packets: spdl.io.VideoPackets,
) -> list[tuple[int, int, int, int, int]]:
    """The pts, dts, duration, flags other than the keyframe flag (e.g. the
    discard flag of decode-only packets) and position of each packet."""
    return [
        (pts, dts, duration, flags & ~_AV_PKT_FLAG_KEY, pos)
        for pts, dts, duration, flags, pos in _libspdl._packet_metadata(packets)
    ]


@contextmanager
def _demux_flags() -> Iterator[list[bool]]:
    """The `for_sampling` flags of the video demuxing that fused functions
    execute (lazy execution)."""
    flags: list[bool] = []
    build = _fuse._LazyGraph._build

    def spy(self: Any, exports: list[int]) -> Any:  # pyre-ignore[2]
        flags.extend(
            kwargs["for_sampling"]
            for op, kwargs, _, _ in self.ops[self._flushed :]
            if op == "demux"
        )
        return build(self, exports)

    _fuse._LazyGraph._build = spy  # pyre-ignore[8]
    try:
        yield flags
    finally:
        _fuse._LazyGraph._build = build  # pyre-ignore[8]


@spdl.io.fuse
def _sample(src: str | bytes, indices: list[int]) -> Any:
    packets = spdl.io.demux_video(src)
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=indices, filter_desc=_FILTER
    )
    return spdl.io.convert_frames(frames)


@spdl.io.fuse(cache=True)
def _sample_cached(src: str | bytes, indices: list[int]) -> Any:
    packets = spdl.io.demux_video(src)
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=indices, filter_desc=_FILTER
    )
    return spdl.io.convert_frames(frames)


@spdl.io.fuse
def _sample_and_clone(src: str | bytes, indices: list[int]) -> Any:
    packets = spdl.io.demux_video(src)
    copy = packets.clone()
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=indices, filter_desc=_FILTER
    )
    return spdl.io.convert_frames(frames), copy


@spdl.io.fuse
def _sample_with_metadata(src: str | bytes, indices: list[int]) -> Any:
    packets = spdl.io.demux_video(src)
    codec = packets.codec
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=indices, filter_desc=_FILTER
    )
    return spdl.io.convert_frames(frames), codec


class SampleDecodeSourceTest(unittest.TestCase):
    @parameterized.expand(list(_CLIPS))
    def test_same_packets_and_frames(self, name: str) -> None:
        """The packets demuxed for sampling have the same timestamps and
        decoding groups as all the packets, and every sampling config gives
        the same frames and timestamps, or the same error, with 1 and 4
        decoder threads."""
        src = _get_clip(self, _CLIPS[name], name)
        full = spdl.io.demux_video(src.path)
        packets = _libspdl._demux_video_for_sampling(src.path)
        # On Windows, local files use the full demux (no positional reads).
        # FFmpeg 4 demuxes VP9 in MP4 with a parser that drops the durations
        # of the packets. A packet without a duration could get one from its
        # payload, so the VP9 clip uses the full demux.
        if not (name == "vp9" and get_ffmpeg_versions()["libavformat"][0] < 59):
            self.assertEqual(
                _libspdl._has_deferred_payloads(packets), sys.platform != "win32"
            )
        self.assertEqual(_metadata(packets), _metadata(full))
        self.assertEqual(
            _libspdl._keyframe_groups(packets), _libspdl._keyframe_groups(full)
        )
        for config_name, config in _CONFIGS:
            for threads in (1, 4):
                with self.subTest(config=config_name, threads=threads):
                    try:
                        expected, expected_ts = _decode(full.clone(), config, threads)
                    except RuntimeError as e:
                        # E.g. a decode-only packet at the end of the H.264
                        # VFR clip (an edit list that ends before the last
                        # frame), which some FFmpeg versions write.
                        with self.assertRaises(type(e)):
                            _decode(packets.clone(), config, threads)
                        continue
                    actual, actual_ts = _decode(packets.clone(), config, threads)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual_ts, expected_ts)

    def test_edit_list(self) -> None:
        """An MP4 with an edit list gives the same packets, and every
        sampling config gives the same result as all the packets: the same
        frames, or the same error."""
        src = get_sample(_EDIT_LIST)
        full = spdl.io.demux_video(src.path)
        packets = _libspdl._demux_video_for_sampling(src.path)
        metadata = _metadata(packets)
        self.assertEqual(metadata, _metadata(full))
        # The packets before the start of the edit list are decode-only.
        self.assertTrue(any(m[3] & _AV_PKT_FLAG_DISCARD for m in metadata))
        for config_name, config in _CONFIGS:
            with self.subTest(config=config_name):
                try:
                    expected, expected_ts = _decode(full.clone(), config)
                except (RuntimeError, IndexError) as e:
                    with self.assertRaises(type(e)):
                        _decode(packets.clone(), config)
                    continue
                actual, actual_ts = _decode(packets.clone(), config)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual_ts, expected_ts)

    def test_fused(self) -> None:
        """Fused `sample_decode_video(demux_video(src))` demuxes for
        sampling, from a path and from bytes, also when it reads the codec,
        and gives the same frames as the fused full demux (also with
        `cache=True`)."""
        src = _get_clip(self, _CLIPS["h264"], "h264")
        with open(src.path, "rb") as f:
            data = f.read()
        indices = [5, 120, 121, 199]
        # The packets are demuxed in full, as `_sample_and_clone` uses them.
        expected = spdl.io.to_numpy(_sample_and_clone(src.path, indices)[0])
        fns: list[tuple[str, Callable[..., Any]]] = [
            ("lazy", lambda s: _sample(s, indices)),
            ("metadata", lambda s: _sample_with_metadata(s, indices)[0]),
            ("cache", lambda s: _sample_cached(s, indices)),
        ]
        for s in (src.path, data):
            for fn_name, fn in fns:
                with self.subTest(bytes=isinstance(s, bytes), fn=fn_name):
                    with _demux_flags() as flags:
                        buffer = fn(s)
                    np.testing.assert_array_equal(spdl.io.to_numpy(buffer), expected)
                    if fn_name != "cache":
                        self.assertEqual(flags, [True])

    def test_fused_other_uses(self) -> None:
        """Packets that another operation uses are demuxed in full: the copy
        has the payloads."""
        src = _get_clip(self, _CLIPS["h264"], "h264")
        with _demux_flags() as flags:
            _, copy = _sample_and_clone(src.path, [5, 120])
        self.assertEqual(flags, [False])
        self.assertFalse(_libspdl._has_deferred_payloads(copy))
        self.assertEqual(len(spdl.io.decode_packets(copy)), 200)

    @parameterized.expand(list(_FULL_DEMUX))
    def test_full_demux(self, name: str) -> None:
        """Containers without a complete index are demuxed in full and give
        the same frames."""
        src = get_sample(_FULL_DEMUX[name])
        packets = _libspdl._demux_video_for_sampling(src.path)
        self.assertFalse(_libspdl._has_deferred_payloads(packets))
        indices = [0, 77, 150]
        expected, _ = _decode(spdl.io.demux_video(src.path), indices)
        np.testing.assert_array_equal(_decode(packets, indices)[0], expected)
        # Fused conversion can differ from the eager filter by rounding, so
        # the fused reference is fused too (`_sample_and_clone` demuxes in
        # full).
        np.testing.assert_array_equal(
            spdl.io.to_numpy(_sample(src.path, indices)),
            spdl.io.to_numpy(_sample_and_clone(src.path, indices)[0]),
        )

    def test_full_demux_options(self) -> None:
        """A source with a protocol, and demux options that change the
        payloads (a decryption key), use the full demux."""
        src = _get_clip(self, _CLIPS["h264"], "h264")
        packets = _libspdl._demux_video_for_sampling(f"file:{src.path}")
        self.assertFalse(_libspdl._has_deferred_payloads(packets))
        cfg = spdl.io.demux_config(format_options={"decryption_key": "00" * 16})
        packets = _libspdl._demux_video_for_sampling(src.path, demux_config=cfg)
        self.assertFalse(_libspdl._has_deferred_payloads(packets))

    def test_payloads_are_not_decoded_directly(self) -> None:
        """The packets without payloads cannot be decoded as a whole."""
        src = _get_clip(self, _CLIPS["h264"], "h264")
        with open(src.path, "rb") as f:
            data = memoryview(f.read())
        packets = _libspdl._demux_video_for_sampling(data)
        self.assertTrue(_libspdl._has_deferred_payloads(packets))
        with self.assertRaisesRegex(ValueError, "no payloads"):
            spdl.io.decode_packets(packets)
