# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import bisect
import unittest
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
import torch

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

# 50 frames at 10 fps (pts 0.0, 0.1, ..., 4.9), keyframes every 20 frames.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=320x240:rate=10 "
    "-frames:v 50 -c:v libx264 -pix_fmt yuv420p -bf 2 -g 20 sample.mp4"
)


def _demux(
    src: SrcInfo, window: tuple[float, float] | None = None
) -> spdl.io.VideoPackets:
    return spdl.io.demux_video(src.path, bsf="h264_mp4toannexb", timestamp=window)


def _expected(pts: list[float], times: list[float]) -> list[int]:
    """The frame displayed at each time: the last frame at or before it."""
    return [bisect.bisect_right(pts, t + 1e-9) - 1 for t in times]


def _cpu_nv12(packets: spdl.io.VideoPackets, sampling_config: Any) -> torch.Tensor:
    frames = spdl.io.sample_decode_video(
        packets, sampling_config=sampling_config, filter_desc="format=pix_fmts=nv12"
    )
    array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
    return torch.from_numpy(
        np.ascontiguousarray(array.reshape(len(frames), -1, array.shape[-1]))
    )


class TestSampleDecodeTimestamps(unittest.TestCase):
    """``sample_decode`` and ``sample_decode_video`` select the frame
    displayed at each time, and accept repeated indices."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = get_sample(_CMD)
        cls.cfg = spdl.io.cuda_config(device_index=0)

    def _full(
        self, decoders: spdl.io.CudaDecoders, window: tuple[float, float] | None
    ) -> tuple[torch.Tensor, list[float]]:
        buffer = decoders.decode(_demux(self.src, window))
        metadata = buffer.metadata
        assert metadata is not None
        return spdl.io.to_torch(buffer).cpu(), list(metadata.timestamps)

    def test_same_frames_as_indices(self) -> None:
        """The frames for the times are those of the equivalent indices, on
        the GPU and on the CPU, with and without a time window."""
        cases = {
            "exact": [0.0, 0.1, 2.0, 4.9],
            "between": [0.05, 1.99, 2.01, 4.95],
            "repeated": [0.3, 0.32, 0.35, 3.0, 3.0],
        }
        with spdl.io.cuda_decoders(self.cfg) as decoders:
            for window in (None, (1.0, 3.0)):
                full, pts = self._full(decoders, window)
                for name, times in cases.items():
                    if window is not None:
                        times = [1.0 + t / 3 for t in times]
                    indices = _expected(pts, times)
                    with self.subTest(window=window, case=name):
                        buffer = decoders.sample_decode(
                            _demux(self.src, window),
                            sampling_config=spdl.io.TimestampSampling(times),
                        )
                        gpu = spdl.io.to_torch(buffer).cpu()
                        self.assertTrue(torch.equal(gpu, full[indices]))
                        metadata = buffer.metadata
                        assert metadata is not None
                        self.assertEqual(
                            list(metadata.timestamps), [pts[i] for i in indices]
                        )
                        by_index = decoders.sample_decode(
                            _demux(self.src, window), sampling_config=indices
                        )
                        self.assertTrue(
                            torch.equal(spdl.io.to_torch(by_index).cpu(), gpu)
                        )
                        cpu = _cpu_nv12(
                            _demux(self.src, window), spdl.io.TimestampSampling(times)
                        )
                        self.assertTrue(torch.equal(cpu, gpu))

    def test_future_and_async(self) -> None:
        """``sample_decode_future`` and ``sample_decode_async`` select the
        same frames."""
        times = [0.0, 0.25, 0.25, 4.5]
        with spdl.io.cuda_decoders(self.cfg) as decoders:
            ref = spdl.io.to_torch(
                decoders.sample_decode(
                    _demux(self.src), sampling_config=spdl.io.TimestampSampling(times)
                )
            ).cpu()
            future = decoders.sample_decode_future(
                _demux(self.src), sampling_config=spdl.io.TimestampSampling(times)
            )

            async def run() -> spdl.io.CUDABuffer:
                return await decoders.sample_decode_async(
                    _demux(self.src), sampling_config=spdl.io.TimestampSampling(times)
                )

            self.assertTrue(torch.equal(spdl.io.to_torch(future.result()).cpu(), ref))
            self.assertTrue(
                torch.equal(spdl.io.to_torch(asyncio.run(run())).cpu(), ref)
            )

    def test_repeated_indices(self) -> None:
        """A repeated index outputs its frame again."""
        indices = [0, 0, 7, 7, 7, 49]
        with spdl.io.cuda_decoders(self.cfg) as decoders:
            full, _ = self._full(decoders, None)
            buffer = decoders.sample_decode(
                _demux(self.src), sampling_config=indices, pix_fmt="nv12"
            )
            self.assertTrue(torch.equal(spdl.io.to_torch(buffer).cpu(), full[indices]))
        cpu = _cpu_nv12(_demux(self.src), indices)
        self.assertTrue(torch.equal(cpu, full[indices]))

    def test_errors(self) -> None:
        """Times outside of the frames, decreasing and non-finite times
        raise, on the GPU and on the CPU."""
        cases: list[tuple[type[Exception], list[float]]] = [
            (IndexError, [-0.01]),
            (IndexError, [5.0]),
            (ValueError, [1.0, 0.5]),
        ]
        with self.assertRaises(ValueError):
            spdl.io.TimestampSampling([float("nan")])
        with spdl.io.cuda_decoders(self.cfg) as decoders:
            for error, times in cases:
                config = spdl.io.TimestampSampling(times)
                with self.subTest(times=times):
                    with self.assertRaises(error):
                        decoders.sample_decode(_demux(self.src), sampling_config=config)
                    with self.assertRaises(error):
                        spdl.io.sample_decode_video(
                            _demux(self.src), sampling_config=config
                        )
            # The last frame lasts until 5.0.
            buffer = decoders.sample_decode(
                _demux(self.src), sampling_config=spdl.io.TimestampSampling([4.99])
            )
            metadata = buffer.metadata
            assert metadata is not None
            self.assertEqual(list(metadata.timestamps), [4.9])


class TestSampleDecodeOptions(unittest.TestCase):
    """``odd_size`` and the color options behave the same through
    ``sample_decode`` as through ``decode``."""

    def test_odd_size(self) -> None:
        # An odd crop of an even clip leaves an odd size.
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            "-i testsrc2=size=320x240:rate=10 -frames:v 30 -pix_fmt yuv420p "
            "-c:v libx264 -g 10 sample.mp4"
        )
        cfg = spdl.io.cuda_config(device_index=0)
        crop = {"crop_right": 1, "crop_bottom": 1}
        indices = [1, 12, 12, 25]
        with spdl.io.cuda_decoders(cfg) as decoders:
            with self.assertRaises(ValueError):
                decoders.sample_decode(
                    _demux(src), sampling_config=indices, odd_size="error", **crop
                )
            full = spdl.io.to_torch(
                decoders.decode(_demux(src), pix_fmt="rgb", **crop)
            ).cpu()
            buffer = decoders.sample_decode(
                _demux(src), sampling_config=indices, pix_fmt="rgb", **crop
            )
            hyp = spdl.io.to_torch(buffer).cpu()
        self.assertEqual(tuple(hyp.shape[-2:]), (238, 318))
        self.assertTrue(torch.equal(hyp, full[indices]))

    def test_color(self) -> None:
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            "-i testsrc2=size=320x240:rate=10 -frames:v 30 "
            "-vf scale=out_color_matrix=bt601:out_range=pc,format=yuvj420p "
            "-colorspace smpte170m -color_range pc -c:v libx264 -g 10 sample.mp4"
        )
        cfg = spdl.io.cuda_config(device_index=0)
        indices = [0, 11, 29]
        with spdl.io.cuda_decoders(cfg) as decoders:
            cases: list[dict[str, Any]] = [
                {},
                {"color_matrix": "bt709", "color_range": "limited"},
                {"color_matrix": "bt2020"},
            ]
            for options in cases:
                with self.subTest(options=options):
                    full = spdl.io.to_torch(
                        decoders.decode(
                            _demux(src),
                            pix_fmt="rgb",
                            **options,
                        )
                    ).cpu()
                    buffer = decoders.sample_decode(
                        _demux(src), sampling_config=indices, pix_fmt="rgb", **options
                    )
                    self.assertTrue(
                        torch.equal(spdl.io.to_torch(buffer).cpu(), full[indices])
                    )
