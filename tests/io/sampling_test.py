# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The sampling configs of `sample_decode_video`."""

import subprocess
import unittest
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import spdl.io
from spdl.io import _sampling

from ..fixture import assert_rgb_close, FFMPEG_CLI, get_sample, SrcInfo

# 60 frames at 10 fps (timestamps 0.0, 0.1, ..., 5.9), keyframes every 20.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10 "
    "-frames:v 60 -g 20 -c:v libx264 -pix_fmt yuv420p -bf 2 sample.mp4"
)
_NUM_FRAMES = 60


def _frames(frames: Any) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


# The RGB24 conversion of the filter graph, as filters that change the number
# of frames (`fps`) give it. (The `null` filter keeps the filter graph: a pixel
# format conversion alone takes SPDL's kernel.)
_FILTER_GRAPH_RGB24 = "format=pix_fmts=rgb24,null"


class TestSamplingConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = get_sample(_CMD)
        cls.audio = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=d=1 sample.wav"
        )
        cls.full = _frames(
            spdl.io.decode_packets(
                spdl.io.demux_video(cls.src.path), filter_desc="format=pix_fmts=rgb24"
            )
        )

    def _packets(self) -> spdl.io.VideoPackets:
        return spdl.io.demux_video(self.src.path)

    def _sample(
        self, config: Any, filter_desc: str = "format=pix_fmts=rgb24"
    ) -> tuple[np.ndarray, list[float]]:
        frames = spdl.io.sample_decode_video(
            self._packets(), sampling_config=config, filter_desc=filter_desc
        )
        # `convert_frames` consumes the frames.
        timestamps = [f.metadata.timestamps[0] for f in frames]
        return _frames(frames), timestamps

    def _resolve(self, config: Any) -> list[int]:
        return _sampling._resolve_sampling(self._packets(), config)

    def test_index_and_list(self) -> None:
        """`IndexSampling` and a plain list select the same frames."""
        indices = [0, 7, 7, 40, 59]
        for config in (indices, spdl.io.IndexSampling(indices)):
            with self.subTest(config=config):
                frames, _ = self._sample(config)
                np.testing.assert_array_equal(frames, self.full[indices])

    def test_request_order(self) -> None:
        """Indices and times in any order, with repeats, give the frames of
        the sorted selection in the requested order, fused or not."""
        cases: list[tuple[Any, list[int]]] = [
            ([30, 3, 59, 3, 0], [30, 3, 59, 3, 0]),
            (spdl.io.IndexSampling([41, 7, 7, 2]), [41, 7, 7, 2]),
            (spdl.io.TimestampSampling([4.05, 0.5, 2.0, 0.5]), [40, 5, 20, 5]),
            # Ticks 0.25 s apart: the frames displayed at 2.25, 0.0 and 0.5 s.
            (spdl.io.IndexSampling([9, 0, 2], frame_rate=4), [22, 0, 5]),
            (spdl.io.TimestampSampling([2.3, 0.0, 2.3], frame_rate=4), [22, 0, 22]),
        ]

        for config, indices in cases:

            def fused(path: str, config: Any = config) -> Any:
                return spdl.io.convert_frames(
                    spdl.io.sample_decode_video(
                        spdl.io.demux_video(path),
                        sampling_config=config,
                        filter_desc="format=pix_fmts=rgb24",
                    )
                )

            with self.subTest(config=config):
                self.assertEqual(self._resolve(config), indices)
                frames, timestamps = self._sample(config)
                np.testing.assert_array_equal(frames, self.full[indices])
                np.testing.assert_allclose(timestamps, [i / 10 for i in indices])
                # The fused function converts to RGB with SPDL's kernel.
                buffer = spdl.io.fuse(fused)(self.src.path)
                assert_rgb_close(spdl.io.to_numpy(buffer), self.full[indices])

    def test_timestamps(self) -> None:
        """`TimestampSampling` selects the frame displayed at each time."""
        times = [0.0, 0.05, 2.0, 5.95]
        frames, _ = self._sample(spdl.io.TimestampSampling(times))
        np.testing.assert_array_equal(frames, self.full[[0, 0, 20, 59]])

    def test_clips_step(self) -> None:
        """Clips of `frames_per_clip` frames `step` apart, in order of their
        starts, each start a valid one."""
        config = spdl.io.ClipSampling(3, 4, step=5, seed=1)
        indices = self._resolve(config)
        self.assertEqual(len(indices), 12)
        starts = indices[::4]
        self.assertEqual(starts, sorted(starts))
        for s in starts:
            self.assertTrue(0 <= s <= _NUM_FRAMES - 16)
        self.assertEqual(indices, [s + 5 * j for s in starts for j in range(4)])
        frames, _ = self._sample(config)
        np.testing.assert_array_equal(frames, self.full[indices])

    def test_clips_regular(self) -> None:
        """`policy="regular"` spaces the starts evenly from the first to the
        last valid start."""
        self.assertEqual(
            self._resolve(spdl.io.ClipSampling(3, 2, step=10, policy="regular")),
            [0, 10, 24, 34, 49, 59],
        )
        self.assertEqual(
            self._resolve(spdl.io.ClipSampling(1, 3, policy="regular")), [0, 1, 2]
        )

    def test_seeds(self) -> None:
        """The same seed gives the same clips; different seeds differ."""
        a = self._resolve(spdl.io.ClipSampling(4, 4, seed=0))
        self.assertEqual(a, self._resolve(spdl.io.ClipSampling(4, 4, seed=0)))
        self.assertNotEqual(a, self._resolve(spdl.io.ClipSampling(4, 4, seed=1)))

    def test_overlapping_clips(self) -> None:
        """Overlapping clips output their frames clip by clip, each frame
        decoded once (a copy where it repeats), with matching timestamps."""
        # 60 frames: clips of 30 frames start at 0, 10, 20 and 30.
        config = spdl.io.ClipSampling(4, 30, policy="regular")
        indices = self._resolve(config)
        self.assertEqual(indices, [s + j for s in (0, 10, 20, 30) for j in range(30)])
        frames, timestamps = self._sample(config)
        np.testing.assert_array_equal(frames, self.full[indices])
        self.assertEqual(timestamps, [i / 10 for i in indices])

    def test_clips_frame_rate(self) -> None:
        """With `frame_rate`, `step` counts ticks: 0.25 seconds apart at 4 fps.
        Regular starts span the first to the last valid tick."""
        config = spdl.io.ClipSampling(2, 3, policy="regular", frame_rate=4)
        ticks = self._resolve(spdl.io.AllFrames(frame_rate=4))
        last = len(ticks) - 3
        self.assertEqual(
            self._resolve(config), [ticks[s + j] for s in (0, last) for j in range(3)]
        )
        frames, _ = self._sample(config)
        np.testing.assert_array_equal(frames, self.full[self._resolve(config)])

    def test_all_frames(self) -> None:
        """`AllFrames` selects every frame; with `start` and `end`, the frames
        whose timestamps are in [start, end)."""
        frames, timestamps = self._sample(spdl.io.AllFrames())
        np.testing.assert_array_equal(frames, self.full)
        frames, timestamps = self._sample(spdl.io.AllFrames(start=1.05, end=2.0))
        np.testing.assert_array_equal(frames, self.full[11:20])
        self.assertEqual(timestamps, [i / 10 for i in range(11, 20)])

    def test_frame_rate_is_fps_filter(self) -> None:
        """`AllFrames(frame_rate=r, frame_selection="nearest")` gives the frames
        of the `fps=r` filter on the whole video, down and up, for rational and
        decimal rates."""
        for rate, desc in [
            (3, "3"),
            (7.5, "15/2"),
            (Fraction(30000, 1001), "30000/1001"),
            (4.4, "22/5"),
        ]:
            with self.subTest(rate=rate):
                ref = _frames(
                    spdl.io.decode_packets(
                        self._packets(), filter_desc=f"fps={desc},format=pix_fmts=rgb24"
                    )
                )
                frames, _ = self._sample(
                    spdl.io.AllFrames(frame_rate=rate, frame_selection="nearest"),
                    _FILTER_GRAPH_RGB24,
                )
                np.testing.assert_array_equal(frames, ref)

    def test_float_frame_rates(self) -> None:
        """A float rate is the nearest fraction with a small denominator, so it
        fits the native rationals."""
        self.assertEqual(
            spdl.io.AllFrames(frame_rate=29.97).frame_rate, Fraction(2997, 100)
        )
        self.assertEqual(spdl.io.AllFrames(frame_rate=1 / 3).frame_rate, Fraction(1, 3))
        self.assertEqual(
            self._resolve(spdl.io.AllFrames(frame_rate=30000 / 1001)),
            self._resolve(spdl.io.AllFrames(frame_rate=Fraction(30000, 1001))),
        )
        with self.assertRaises(ValueError):
            spdl.io.AllFrames(frame_rate=Fraction(1, 2**40))

    def test_frame_rate_configs(self) -> None:
        """With `frame_rate`, indices count ticks, times snap to the nearest
        tick, and `start`/`end` trim the ticks. The two frame selections
        differ on ticks between frames."""
        # 10 fps frames at 0.0, 0.1, ... and ticks 0.25 s apart: the frame
        # displayed at 0, 0.25 and 0.5 s is the frame at 0.0, 0.2 and 0.5 s.
        # The `fps` filter rounds the frame times to the nearest tick, and each
        # tick takes the last frame rounded to it or before: 0.1, 0.3 and
        # 0.6 s.
        ticks = self._resolve(spdl.io.AllFrames(frame_rate=4))
        self.assertEqual(ticks[:3], [0, 2, 5])
        nearest = self._resolve(
            spdl.io.AllFrames(frame_rate=4, frame_selection="nearest")
        )
        self.assertEqual(nearest[:3], [1, 3, 6])
        self.assertEqual(
            self._resolve(spdl.io.IndexSampling([0, 3, 3, 9], frame_rate=4)),
            [ticks[k] for k in (0, 3, 3, 9)],
        )
        # 0.3 is nearest to tick 1 (0.25); 0.4 to tick 2 (0.5).
        self.assertEqual(
            self._resolve(spdl.io.TimestampSampling([0.3, 0.4], frame_rate=4)),
            [ticks[1], ticks[2]],
        )
        trimmed = self._resolve(spdl.io.AllFrames(frame_rate=4, start=1.0, end=2.0))
        self.assertEqual(trimmed, ticks[4:8])
        self.assertEqual(
            self._resolve(spdl.io.IndexSampling([1], frame_rate=4, start=1.0)),
            [ticks[5]],
        )
        # Without `frame_rate`, `frame_selection` has no effect.
        self.assertEqual(
            self._resolve(spdl.io.AllFrames(frame_selection="nearest")),
            list(range(_NUM_FRAMES)),
        )

    def test_config_errors(self) -> None:
        cases: list[tuple[type[Exception], Any]] = [
            (
                ValueError,
                lambda: spdl.io.ClipSampling(
                    2,
                    4,
                    policy="uniform",  # pyrefly: ignore[bad-argument-type]
                ),
            ),
            (ValueError, lambda: spdl.io.ClipSampling(0, 4)),
            (ValueError, lambda: spdl.io.ClipSampling(2, 0)),
            (ValueError, lambda: spdl.io.ClipSampling(2, 4, step=0)),
            (ValueError, lambda: spdl.io.AllFrames(frame_rate=0)),
            (ValueError, lambda: spdl.io.AllFrames(frame_rate=float("nan"))),
            (ValueError, lambda: spdl.io.AllFrames(start=2.0, end=1.0)),
            (ValueError, lambda: spdl.io.AllFrames(end=float("inf"))),
            (
                ValueError,
                lambda: spdl.io.AllFrames(
                    frame_rate=4,
                    frame_selection="fps",  # pyrefly: ignore[bad-argument-type]
                ),
            ),
            (TypeError, lambda: spdl.io.AllFrames(15)),  # pyre-ignore[19]
            (TypeError, lambda: spdl.io.IndexSampling([0], 15)),  # pyre-ignore[19]
            (ValueError, lambda: spdl.io.IndexSampling([])),
            (ValueError, lambda: spdl.io.TimestampSampling([])),
            (ValueError, lambda: spdl.io.TimestampSampling([0.0, float("nan")])),
            (ValueError, lambda: spdl.io.TimestampSampling([float("inf")])),
        ]
        for i, (error, make) in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(error):
                make()

    def test_selection_errors(self) -> None:
        cases: list[tuple[type[Exception], Any]] = [
            # A clip that does not fit.
            (ValueError, spdl.io.ClipSampling(1, 31, step=2)),
            (ValueError, spdl.io.ClipSampling(1, 4, frame_rate=0.5)),
            (IndexError, spdl.io.IndexSampling([3], start=5.65)),
            (IndexError, spdl.io.TimestampSampling([1.0], start=2.0)),
            (IndexError, spdl.io.TimestampSampling([7.0], frame_rate=5)),
            (ValueError, spdl.io.AllFrames(start=10.0)),
            (IndexError, [-1]),
            (IndexError, [60]),
            (IndexError, spdl.io.TimestampSampling([-0.1])),
            (IndexError, spdl.io.TimestampSampling([6.0])),
            (TypeError, "0, 1"),
            (TypeError, 3),
        ]
        for config, (error, value) in enumerate(cases):
            with self.subTest(case=config), self.assertRaises(error):
                spdl.io.sample_decode_video(self._packets(), sampling_config=value)

    def test_arguments(self) -> None:
        """`sampling_config` (or the deprecated `indices`) is required, and
        they are exclusive; `timestamps` is not accepted; `decode_packets` has
        no sampling."""
        cases: list[dict[str, Any]] = [{}, {"indices": [0], "sampling_config": [0]}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                spdl.io.sample_decode_video(self._packets(), **kwargs)
        with self.assertRaises(TypeError):
            # pyrefly: ignore[unexpected-keyword]
            spdl.io.sample_decode_video(self._packets(), timestamps=[0.0])
        with self.assertRaises(TypeError):
            # pyrefly: ignore[no-matching-overload]
            spdl.io.decode_packets(self._packets(), sampling_config=[0])

    def test_deprecated_indices(self) -> None:
        """The positional `indices` still works, with a `DeprecationWarning`."""
        with self.assertWarns(DeprecationWarning):
            frames = spdl.io.sample_decode_video(
                self._packets(), [3, 9, 9], filter_desc="format=pix_fmts=rgb24"
            )
        np.testing.assert_array_equal(_frames(frames), self.full[[3, 9, 9]])
        with self.assertWarns(DeprecationWarning):
            frames = spdl.io.sample_decode_video(self._packets(), indices=[3])
        self.assertEqual(len(frames), 1)

    def test_index_containers(self) -> None:
        """Indices can be given in any sized iterable of integers, NumPy arrays
        included, also through the deprecated `indices`."""
        ref = self._resolve([0, 2, 4])
        for indices in (range(0, 6, 2), np.arange(0, 6, 2), (0, 2, 4)):
            with self.subTest(indices=indices):
                self.assertEqual(self._resolve(indices), ref)
        with self.assertWarns(DeprecationWarning):
            frames = spdl.io.sample_decode_video(self._packets(), np.arange(3))
        self.assertEqual(len(frames), 3)
        with self.assertRaises(TypeError):
            spdl.io.IndexSampling([0.5])  # pyrefly: ignore[bad-argument-type]

    def test_filter_warnings(self) -> None:
        """Filters that process each frame on their own, and the default, do
        not warn; temporal, timing and unknown filters do, and run on the
        selected frames."""
        quiet: list[str | None] = [
            None,
            "format=pix_fmts=rgb24",
            "scale=w=32:h=24,crop=w=16:h=16,format=pix_fmts=gray",
            "hflip,vflip",
            "fade=t=in:st=0:d=1",
            spdl.io.get_video_filter_desc(scale_width=32, scale_height=24),
        ]
        for desc in quiet:
            with self.subTest(desc=desc), warnings.catch_warnings():
                warnings.simplefilter("error")
                spdl.io.sample_decode_video(
                    self._packets(), sampling_config=[0, 5], filter_desc=desc
                )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spdl.io.sample_decode_video(self._packets(), sampling_config=[0, 5])
        loud = [
            "fps=5",
            "trim=end_frame=2",
            "select='eq(n\\,0)'",
            "yadif",
            "tmix=frames=3",
            "my_filter",
            "fade=in:0:30",
            "fade=t=in:s=0:n=30",
            "drawtext=text=%{n}:fontsize=8",
            spdl.io.get_video_filter_desc(frame_rate=(5, 1)),
        ]
        for desc in loud:
            with (
                self.subTest(desc=desc),
                self.assertWarnsRegex(UserWarning, "frame_rate"),
            ):
                try:
                    spdl.io.sample_decode_video(
                        self._packets(), sampling_config=[0, 10], filter_desc=desc
                    )
                except RuntimeError:
                    pass  # An unknown filter fails after the warning.

    def test_filter_names(self) -> None:
        """Filter names are found across labels, options, quotes and escaped
        separators."""
        self.assertEqual(
            _sampling._filter_names(
                "[in]scale=w=32:h=24,select='eq(n,0)';[a]fps=fps=5[out],"
                "drawtext=text=a\\,b"
            ),
            ["scale", "select", "fps", "drawtext"],
        )
        # `fade` by time and `drawtext` without the frame number are per frame.
        self.assertTrue(_sampling._is_per_frame("fade=t=out:st=4:d=1"))
        self.assertTrue(_sampling._is_per_frame("drawtext=text=%{pts}:x=1"))
        for desc in ("fade=in:0:30", "fade=n=5", "drawtext=text=%{n}"):
            with self.subTest(desc=desc):
                self.assertFalse(_sampling._is_per_frame(desc))

    def test_frame_count_changing_filter(self) -> None:
        """A frame-count changing filter runs on the selected frames only, each
        once in display order: `fps=` fills the time between them by
        repeating each. A selection with repeated frames or overlapping clips
        gives the frames of its sorted unique frames."""

        def run(config: Any) -> tuple[np.ndarray, list[float]]:
            with self.assertWarns(UserWarning):
                frames = spdl.io.sample_decode_video(
                    self._packets(),
                    sampling_config=config,
                    filter_desc="fps=5,format=pix_fmts=rgb24",
                )
            timestamps = [f.metadata.timestamps[0] for f in frames]
            return _frames(frames), timestamps

        full = _frames(
            spdl.io.decode_packets(self._packets(), filter_desc=_FILTER_GRAPH_RGB24)
        )
        array, timestamps = run([0, 10, 20])  # 1 second apart at 10 fps
        # 5 frames per second from the first selected frame to the last.
        self.assertEqual(timestamps[:10], [i / 5 for i in range(10)])
        for t, frame in zip(timestamps, array):
            np.testing.assert_array_equal(frame, full[10 * int(t)])
        np.testing.assert_array_equal(run([0, 10, 10, 20])[0], array)
        # Clips starting at 0, 15 and 30 cover all the frames.
        np.testing.assert_array_equal(
            run(spdl.io.ClipSampling(3, 30, policy="regular"))[0],
            run(list(range(_NUM_FRAMES)))[0],
        )

    def test_fused(self) -> None:
        """Under `spdl.io.fuse`, `sample_decode_video` gives the eager frames,
        for recorded selections and for those that need the packets."""
        configs: list[Any] = [
            [0, 10, 20],
            [0, 10, 10, 20],
            spdl.io.TimestampSampling([0.0, 1.0]),
            spdl.io.ClipSampling(2, 3, seed=0),
            spdl.io.AllFrames(frame_rate=3),
        ]
        for config in configs:

            def run(path: str, config: Any = config) -> np.ndarray:
                frames = spdl.io.sample_decode_video(
                    spdl.io.demux_video(path),
                    sampling_config=config,
                    filter_desc="format=pix_fmts=rgb24",
                )
                return spdl.io.to_numpy(spdl.io.convert_frames(frames))

            with self.subTest(config=config):
                # The frames are only converted, so fused, they are decoded
                # into the buffer, and converted to RGB with SPDL's kernel.
                assert_rgb_close(spdl.io.fuse(run)(self.src.path), run(self.src.path))


def _encode(codec: str, vsync: str) -> str:
    """5 seconds of 64x48 video at 24 fps, keyframes every 30 frames. With
    `vsync` (VFR): frame times jump by 2.5 frames after 40 frames, and by 1.5
    frames after 80 (0 to ~5.3 seconds)."""
    pts = (
        f"-vf setpts='(N+gte(N\\,40)*1.5+gte(N\\,80)*0.5)/(24*TB)' {vsync} "
        if vsync
        else ""
    )
    args = {
        "h264": "-c:v libx264 -bf 2",
        "hevc": "-c:v libx265 -x265-params log-level=error",
        "vp9": "-c:v libvpx-vp9 -deadline realtime",
    }[codec]
    ext = "webm" if codec == "vp9" else "mp4"
    return (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=24 "
        f"-frames:v 120 {pts}-g 30 -pix_fmt yuv420p {args} sample.{ext}"
    )


def _get_clip(test: unittest.TestCase, codec: str, vfr: bool) -> SrcInfo:
    """The clip of `_encode`. Skips the test if this FFmpeg cannot encode it
    (no `libx265`, or `libvpx-vp9` failing on some Windows builds); H.264 must
    work."""
    # `-fps_mode` is FFmpeg 5.1 and later; `-vsync` is the older option.
    error = None
    for vsync in ("-fps_mode vfr", "-vsync vfr") if vfr else ("",):
        try:
            return get_sample(_encode(codec, vsync))
        except subprocess.CalledProcessError as e:
            error = e
    if codec == "h264":
        raise AssertionError(f"Failed to encode the H.264 clip: {error}")
    test.skipTest(f"This FFmpeg cannot encode the {codec} clip: {error}")
    raise AssertionError("unreachable")


class TestFrameRateMatchesFpsFilter(unittest.TestCase):
    def test_codecs_cfr_vfr(self) -> None:
        """`AllFrames(frame_rate=r, frame_selection="nearest")` gives the frames
        of the `fps=r` filter on the whole video, `AllFrames(frame_rate=r)`
        the frames displayed at the ticks (as `TimestampSampling` at the tick
        times), and `AllFrames(start, end)` the frames with timestamps in
        [start, end), for H.264, HEVC and VP9, with constant and variable
        frame rates."""
        for codec in ("h264", "hevc", "vp9"):
            for vfr in (False, True):
                src = None
                with self.subTest(codec=codec, vfr=vfr, encode=True):
                    src = _get_clip(self, codec, vfr)
                if src is None:
                    continue
                for rate in (Fraction(1), Fraction(15), Fraction(30000, 1001)):
                    with self.subTest(codec=codec, vfr=vfr, rate=rate):
                        ref = _frames(
                            spdl.io.decode_packets(
                                spdl.io.demux_video(src.path),
                                filter_desc=f"fps={rate},format=pix_fmts=rgb24",
                            )
                        )
                        frames = spdl.io.sample_decode_video(
                            spdl.io.demux_video(src.path),
                            sampling_config=spdl.io.AllFrames(
                                frame_rate=rate, frame_selection="nearest"
                            ),
                            filter_desc=_FILTER_GRAPH_RGB24,
                        )
                        np.testing.assert_array_equal(_frames(frames), ref)
                    with self.subTest(
                        codec=codec, vfr=vfr, rate=rate, rule="displayed"
                    ):
                        packets = spdl.io.demux_video(src.path)
                        pts = sorted(packets.get_timestamps())
                        # The ticks before the start of the last frame, so that
                        # the end of the last frame does not matter.
                        times = []
                        while (t := pts[0] + len(times) / rate) < pts[-1]:
                            times.append(float(t))
                        displayed = _sampling._resolve_sampling(
                            packets, spdl.io.AllFrames(frame_rate=rate)
                        )
                        self.assertEqual(
                            displayed[: len(times)],
                            _sampling._resolve_sampling(
                                packets, spdl.io.TimestampSampling(times)
                            ),
                        )
                with self.subTest(codec=codec, vfr=vfr, trim=True):
                    full = spdl.io.decode_packets(
                        spdl.io.demux_video(src.path),
                        filter_desc="format=pix_fmts=rgb24",
                    )
                    timestamps = list(full.metadata.timestamps)
                    keep = [i for i, t in enumerate(timestamps) if 1.0 <= t < 3.5]
                    frames = spdl.io.sample_decode_video(
                        spdl.io.demux_video(src.path),
                        sampling_config=spdl.io.AllFrames(start=1.0, end=3.5),
                        filter_desc="format=pix_fmts=rgb24",
                    )
                    np.testing.assert_array_equal(_frames(frames), _frames(full)[keep])


class TestFrameRateTickCount(unittest.TestCase):
    """The number of ticks of `frame_rate` and their frames, on a clip of 32
    frames at 30 fps (frame `i` is displayed in [i / 30, (i + 1) / 30) seconds,
    so the video is displayed in [0, 16 / 15) seconds). The MP4 time base
    (1/15360 seconds) makes many tick times inexact as floating-point numbers.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=30 "
            "-frames:v 32 -c:v libx264 -bf 0 -pix_fmt yuv420p sample.mp4"
        )

    def _resolve(self, config: spdl.io.AllFrames) -> list[int]:
        return _sampling._resolve_sampling(spdl.io.demux_video(self.src.path), config)

    def test_displayed(self) -> None:
        """A tick at time `t` gives the frame displayed at `t`. The ticks are
        in [start, end), or in [0, 16 / 15) without `start` and `end`."""
        for rate, start, end, ticks in [
            # A tick at the start of each frame.
            (30, None, None, range(32)),
            # 16 ticks; the tick at 16 / 15 seconds is at the end of the video.
            (15, None, None, range(16)),
            # 7 * 16 / 15 = 7.47, so 8 ticks.
            (7, None, None, range(8)),
            (24, None, None, range(26)),
            # The ticks at 3 / 15 to 11 / 15 seconds.
            (15, 0.2, 0.8, range(3, 12)),
            (30, 0.5, None, range(15, 32)),
        ]:
            with self.subTest(rate=rate, start=start, end=end):
                config = spdl.io.AllFrames(frame_rate=rate, start=start, end=end)
                self.assertEqual(self._resolve(config), [k * 30 // rate for k in ticks])

    def test_ticks_at_frame_starts(self) -> None:
        """At 15 fps on 30 fps frames with the time base 1/15360 seconds, each
        tick `k` is at the start of frame `2 * k` (`k * 1024` in the time
        base). In floating point, `k / 15` is below the frame time for some
        `k` (for example 23, 31 and 46), but the tick gives frame `2 * k`."""
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=30 "
            "-frames:v 96 -c:v libx264 -bf 0 -pix_fmt yuv420p sample.mp4"
        )
        frames = _sampling._resolve_sampling(
            spdl.io.demux_video(src.path), spdl.io.AllFrames(frame_rate=15)
        )
        self.assertEqual(frames, [2 * k for k in range(48)])

    def test_nearest(self) -> None:
        """The ticks of the `fps` filter of the same FFmpeg, which rounds the
        end of the video (16 / 15 seconds) to a tick (FFmpeg 5.1 gives one
        tick less than other versions at 24 and 30 fps), and `start` and `end`
        keep the ticks in [start, end)."""
        for rate in (30, 15, 7, 24):
            with self.subTest(rate=rate):
                frames = spdl.io.decode_packets(
                    spdl.io.demux_video(self.src.path), filter_desc=f"fps={rate}"
                )
                config = spdl.io.AllFrames(frame_rate=rate, frame_selection="nearest")
                self.assertEqual(len(self._resolve(config)), len(frames))
        config = spdl.io.AllFrames(
            frame_rate=15, frame_selection="nearest", start=0.2, end=0.8
        )
        self.assertEqual(len(self._resolve(config)), 9)
