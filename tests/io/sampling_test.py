# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The sampling configs of `sample_decode_video`."""

import unittest
from typing import Any

import numpy as np
import spdl.io
from spdl.io import _sampling

from ..fixture import FFMPEG_CLI, get_sample

# 60 frames at 10 fps (timestamps 0.0, 0.1, ..., 5.9), keyframes every 20.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10 "
    "-frames:v 60 -g 20 -c:v libx264 -pix_fmt yuv420p -bf 2 sample.mp4"
)
_NUM_FRAMES = 60


def _frames(frames: Any) -> np.ndarray:
    return spdl.io.to_numpy(spdl.io.convert_frames(frames))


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

    def _sample(self, config: Any) -> tuple[np.ndarray, list[float]]:
        frames = spdl.io.sample_decode_video(
            self._packets(), sampling_config=config, filter_desc="format=pix_fmts=rgb24"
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
            (ValueError, [3, 1]),
            (IndexError, [-1]),
            (IndexError, [60]),
            (ValueError, spdl.io.TimestampSampling([2.0, 1.0])),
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

    def test_fused(self) -> None:
        """Under `spdl.io.fuse`, `sample_decode_video` gives the eager frames,
        for recorded selections and for those that need the packets."""
        configs: list[Any] = [
            [0, 10, 20],
            [0, 10, 10, 20],
            spdl.io.TimestampSampling([0.0, 1.0]),
            spdl.io.ClipSampling(2, 3, seed=0),
        ]
        for config in configs:

            def run(path: str, config: Any = config) -> object:
                frames = spdl.io.sample_decode_video(
                    spdl.io.demux_video(path),
                    sampling_config=config,
                    filter_desc="format=pix_fmts=rgb24",
                )
                return spdl.io.to_numpy(spdl.io.convert_frames(frames))

            with self.subTest(config=config):
                np.testing.assert_array_equal(
                    spdl.io.fuse(run)(self.src.path), run(self.src.path)
                )
