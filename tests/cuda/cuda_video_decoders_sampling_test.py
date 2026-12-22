# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The sampling configs of ``CudaVideoDecoders.sample_decode``: the same frames as
the CPU ``sample_decode_video``."""

import asyncio
import unittest
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
import torch
from spdl.io import _sampling

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

# 120 frames at 10 fps, keyframes every 20 frames.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=320x240:rate=10 "
    "-frames:v 120 -c:v libx264 -pix_fmt yuv420p -bf 2 -g 20 -sc_threshold 0 "
    "sample.mp4"
)


def _demux(src: SrcInfo) -> spdl.io.VideoPackets:
    return spdl.io.demux_video(src.path, bsf="h264_mp4toannexb")


def _cpu_nv12(src: SrcInfo, config: Any) -> tuple[torch.Tensor, list[float]]:
    frames = spdl.io.sample_decode_video(
        spdl.io.demux_video(src.path),
        sampling_config=config,
        filter_desc="format=pix_fmts=nv12",
    )
    # `convert_frames` consumes the frames.
    timestamps = [f.metadata.timestamps[0] for f in frames]
    array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
    return (
        torch.from_numpy(
            np.ascontiguousarray(array.reshape(len(timestamps), -1, array.shape[-1]))
        ),
        timestamps,
    )


def _gpu(buffer: spdl.io.CUDABuffer) -> tuple[torch.Tensor, list[float]]:
    metadata = buffer.metadata
    assert metadata is not None
    return spdl.io.to_torch(buffer).cpu(), list(metadata.timestamps)


_CONFIGS: dict[str, Any] = {
    "list": [3, 3, 41, 80, 119],
    "index": spdl.io.IndexSampling([0, 21, 21, 22, 100]),
    "timestamp": spdl.io.TimestampSampling([0.0, 2.05, 2.05, 11.95]),
    "clips_random": spdl.io.ClipSampling(3, 4, step=3, seed=7),
    "clips_regular": spdl.io.ClipSampling(4, 3, step=10, policy="regular"),
    "clips_rate": spdl.io.ClipSampling(3, 4, seed=2, frame_rate=4),
    "all_rate_down": spdl.io.AllFrames(frame_rate=3),
    "all_rate_up": spdl.io.AllFrames(frame_rate=25, start=1.0, end=2.0),
    "all_trimmed": spdl.io.AllFrames(start=2.5, end=4.0),
    "index_rate": spdl.io.IndexSampling([0, 5, 5, 17], frame_rate=2.5),
    "timestamp_rate": spdl.io.TimestampSampling([0.1, 3.33, 3.4], frame_rate=6),
    "clips_trimmed": spdl.io.ClipSampling(2, 5, step=2, seed=3, start=3.0, end=9.0),
    # Any order, with repeats.
    "list_unsorted": [80, 3, 119, 3, 41],
    "index_unsorted": spdl.io.IndexSampling([100, 21, 0, 21, 22]),
    "timestamp_unsorted": spdl.io.TimestampSampling([11.95, 0.0, 2.05, 0.0]),
    "index_rate_unsorted": spdl.io.IndexSampling([17, 0, 5, 5], frame_rate=2.5),
}


class TestCudaSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = get_sample(_CMD)
        cls.cfg = spdl.io.cuda_config(device_index=0)

    def test_same_frames_as_cpu(self) -> None:
        """Every config selects the same frames, with the same timestamps, as
        the CPU decoding, through each method, with and without spreading the
        clip over lanes."""
        for num_lanes in (1, 4):
            with spdl.io.cuda_video_decoders(self.cfg, num_lanes=num_lanes) as decoders:
                for name, config in _CONFIGS.items():
                    with self.subTest(name=name, num_lanes=num_lanes):
                        ref, ref_ts = _cpu_nv12(self.src, config)

                        async def decode_async(config: Any = config) -> Any:
                            return await decoders.sample_decode_async(
                                _demux(self.src), sampling_config=config
                            )

                        for buffer in (
                            decoders.sample_decode(
                                _demux(self.src), sampling_config=config
                            ),
                            decoders.sample_decode_future(
                                _demux(self.src), sampling_config=config
                            ).result(),
                            asyncio.run(decode_async()),
                        ):
                            frames, timestamps = _gpu(buffer)
                            self.assertTrue(torch.equal(frames, ref))
                            self.assertEqual(timestamps, ref_ts)

    def test_overlapping_clips(self) -> None:
        """Overlapping clips across keyframe groups output their frames clip
        by clip (each frame decoded once), also when the clip is split over
        lanes."""
        # 120 frames: clips spanning 39 frames start at 0, 27, 54 and 81.
        config = spdl.io.ClipSampling(4, 20, step=2, policy="regular")
        indices = [s + 2 * j for s in (0, 27, 54, 81) for j in range(20)]
        self.assertEqual(_sampling._resolve_sampling(_demux(self.src), config), indices)
        ref, ref_ts = _cpu_nv12(self.src, config)
        for num_lanes in (1, 4):
            with spdl.io.cuda_video_decoders(self.cfg, num_lanes=num_lanes) as decoders:
                full = spdl.io.to_torch(decoders.decode(_demux(self.src))).cpu()
                buffer = decoders.sample_decode(
                    _demux(self.src), sampling_config=config
                )
            frames, timestamps = _gpu(buffer)
            with self.subTest(num_lanes=num_lanes):
                self.assertTrue(torch.equal(frames, full[indices]))
                self.assertTrue(torch.equal(frames, ref))
                self.assertEqual(timestamps, ref_ts)

    def test_request_order(self) -> None:
        """Unsorted, repeated indices output the frames in the order given,
        also when the frames are spread over lanes."""
        indices = [100, 21, 0, 21, 119, 41]
        for num_lanes in (1, 4):
            with spdl.io.cuda_video_decoders(self.cfg, num_lanes=num_lanes) as decoders:
                full = spdl.io.to_torch(decoders.decode(_demux(self.src))).cpu()
                buffer = decoders.sample_decode(
                    _demux(self.src), sampling_config=indices
                )
            frames, timestamps = _gpu(buffer)
            with self.subTest(num_lanes=num_lanes):
                self.assertTrue(torch.equal(frames, full[indices]))
                np.testing.assert_allclose(timestamps, [i / 10 for i in indices])

    def test_reshape_to_clips(self) -> None:
        """The flat output reshapes to one clip per row."""
        config = spdl.io.ClipSampling(2, 5, seed=0)
        with spdl.io.cuda_video_decoders(self.cfg) as decoders:
            buffer = decoders.sample_decode(
                _demux(self.src), sampling_config=config, pix_fmt="rgb"
            )
        frames = spdl.io.to_torch(buffer)
        clips = frames.reshape(2, 5, *frames.shape[1:])
        self.assertEqual(tuple(clips.shape), (2, 5, 3, 240, 320))

    def test_arguments(self) -> None:
        """`sampling_config` is keyword-only and required; `timestamps` and
        `indices` are not accepted."""
        with spdl.io.cuda_video_decoders(self.cfg) as decoders:
            with self.assertRaises(TypeError):
                decoders.sample_decode(_demux(self.src), [0])  # pyre-ignore[19]
            with self.assertRaises(TypeError):
                decoders.sample_decode_future(_demux(self.src), [0])  # pyre-ignore[19]
            with self.assertRaises(TypeError):
                decoders.sample_decode(_demux(self.src))  # pyre-ignore[20]
            cases: list[dict[str, Any]] = [{"timestamps": [0.0]}, {"indices": [0]}]
            for kwargs in cases:
                with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                    decoders.sample_decode(_demux(self.src), **kwargs)
            with self.assertRaises(ValueError):
                decoders.sample_decode(
                    _demux(self.src), sampling_config=spdl.io.ClipSampling(1, 200)
                )


# Cut at 1.3 seconds with stream copy, between keyframes: the edit list of the
# MP4 makes the packets from the keyframe before the cut to the cut
# decode-only (decoded as references, but not displayed).
_CUT_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=320x240:rate=25 "
    "-frames:v 125 -c:v libx264 -pix_fmt yuv420p -bf 2 -g 30 full.mp4 && "
    f"{FFMPEG_CLI} -hide_banner -y -ss 1.3 -i full.mp4 -c copy cut.mp4 && "
    "rm full.mp4"
)


class TestCudaEditList(unittest.TestCase):
    def test_decode_only_packets(self) -> None:
        """The frames of decode-only packets are not output, as on the CPU:
        `decode` and streaming output the displayed frames, and index-based
        selections index them."""
        src = get_sample(_CUT_CMD)
        cpu = spdl.io.decode_packets(
            spdl.io.demux_video(src.path), filter_desc="format=pix_fmts=nv12"
        )
        num_frames = len(cpu)
        self.assertLess(num_frames, len(_demux(src)))
        configs: list[Any] = [
            [0, 1, 2, 40, num_frames - 1],
            spdl.io.ClipSampling(3, 8, seed=0),
            spdl.io.AllFrames(frame_rate=10),
            spdl.io.TimestampSampling([0.0, 1.0, 2.5]),
        ]
        cfg = spdl.io.cuda_config(device_index=0)
        streamed = [
            spdl.io.to_torch(buffer).cpu()
            for buffer in spdl.io.streaming_load_video_nvdec(
                src.path, cfg, num_frames=16
            )
        ]
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            full, _ = _gpu(decoders.decode(_demux(src)))
        self.assertTrue(torch.equal(torch.cat(streamed), full))
        for num_lanes in (1, 4):
            with spdl.io.cuda_video_decoders(cfg, num_lanes=num_lanes) as decoders:
                frames, timestamps = _gpu(decoders.decode(_demux(src)))
                with self.subTest(num_lanes=num_lanes):
                    self.assertEqual(len(frames), num_frames)
                    self.assertEqual(timestamps, list(cpu.metadata.timestamps))
                for config in configs:
                    with self.subTest(num_lanes=num_lanes, config=config):
                        ref, ref_ts = _cpu_nv12(src, config)
                        frames, timestamps = _gpu(
                            decoders.sample_decode(_demux(src), sampling_config=config)
                        )
                        self.assertTrue(torch.equal(frames, ref))
                        self.assertEqual(timestamps, ref_ts)
