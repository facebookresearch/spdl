# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`NvDecDecoder` against FFmpeg's decoding on the CPU."""

import unittest
from typing import Any

import spdl.io
import spdl.io.utils
import torch
from spdl.io._composite import _packet_stream
from spdl.io.lib import _libspdl

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

DEFAULT_CUDA = 0
NUM_FRAMES = 75

_CLIPS = [
    ("h264", "-c:v libx264 -g 30 -bf 3 sample.mp4"),
    ("hevc", "-c:v libx265 -x265-params bframes=4 sample.mp4"),
    ("vp9", "-c:v libvpx-vp9 sample.webm"),
]


def _make_clip(encode: str) -> SrcInfo:
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=320x240,format=yuv420p "
        f"-frames:v {NUM_FRAMES} {encode}"
    )


def _crop_nv12(
    nv12: torch.Tensor,
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int = 0,
    crop_bottom: int = 0,
) -> torch.Tensor:
    """Crop NV12 frames (`[N, H * 3 / 2, W]`) by even numbers of pixels."""
    h, w = nv12.shape[1] * 2 // 3, nv12.shape[2]
    y = nv12[:, crop_top : h - crop_bottom, crop_left : w - crop_right]
    uv = nv12[
        :, h + crop_top // 2 : h + (h - crop_bottom) // 2, crop_left : w - crop_right
    ]
    return torch.cat([y, uv], dim=1)


def _cpu_nv12(packets: spdl.io.VideoPackets, **crop: int) -> torch.Tensor:
    """NV12 frames decoded by FFmpeg on the CPU, the exact reference for 8-bit
    H.264, HEVC and VP9."""
    frames = spdl.io.decode_packets(packets, filter_desc="format=nv12")
    nv12 = spdl.io.to_torch(spdl.io.convert_frames(frames))
    return _crop_nv12(nv12.reshape(nv12.shape[0], -1, nv12.shape[-1]), **crop)


def _decoder(path: str, **params: Any) -> spdl.io.NvDecDecoder:
    cfg = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    return spdl.io.nvdec_decoder(
        cfg, spdl.io.Demuxer(path).video_codec, use_cache=False, **params
    )


def _stream(
    decoder: spdl.io.NvDecDecoder, path: str, num_frames: int
) -> list[spdl.io.CUDABuffer]:
    batches = []
    for packets in _packet_stream(spdl.io.Demuxer(path), num_frames):
        batches += decoder.streaming_decode_packets(packets)
    return batches + list(decoder.flush())


def _cat(batches: list[spdl.io.CUDABuffer]) -> torch.Tensor:
    return torch.cat([spdl.io.to_torch(b).cpu() for b in batches])


class TestNvDecDecoder(unittest.TestCase):
    def test_streaming(self) -> None:
        """Batches of `num_frames` frames (the last one with the rest) with
        the frames and timestamps of the CPU decoding, for each codec."""
        for codec, encode in _CLIPS:
            clip = _make_clip(encode)
            ref = _cpu_nv12(spdl.io.demux_video(clip.path))
            expected = sorted(spdl.io.demux_video(clip.path).get_timestamps())
            for num_frames in (1, 8, 32):
                with self.subTest(codec=codec, num_frames=num_frames):
                    decoder = _decoder(clip.path)
                    decoder.init_buffer(num_frames)
                    batches = _stream(decoder, clip.path, num_frames)
                    sizes = [b.__cuda_array_interface__["shape"][0] for b in batches]
                    self.assertEqual(sizes[:-1], [num_frames] * (len(sizes) - 1))
                    torch.testing.assert_close(_cat(batches), ref, rtol=0, atol=0)
                    seconds = []
                    for b in batches:
                        assert b.metadata is not None
                        seconds += b.metadata.timestamps
                    torch.testing.assert_close(seconds, expected)

    def test_streaming_crop(self) -> None:
        """Cropped batches are the crop of the CPU decoding."""
        clip = _make_clip(_CLIPS[0][1])
        crop = {"crop_left": 100, "crop_top": 40, "crop_right": 50, "crop_bottom": 80}
        decoder = _decoder(clip.path, **crop)
        decoder.init_buffer(8)
        hyp = _cat(_stream(decoder, clip.path, 8))
        ref = _cpu_nv12(spdl.io.demux_video(clip.path), **crop)
        torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_decode_packets(self) -> None:
        """NV12 frames of a clip, a time window and a crop, per codec."""
        for codec, encode in _CLIPS:
            clip = _make_clip(encode)
            bsf = f"{codec}_mp4toannexb" if codec in ("h264", "hevc") else None
            for window, crop in (
                (None, {}),
                ((1.0, 2.0), {}),
                (None, {"crop_left": 100, "crop_right": 50}),
            ):
                with self.subTest(codec=codec, window=window, crop=crop):
                    packets = spdl.io.demux_video(clip.path, timestamp=window, bsf=bsf)
                    hyp = _decoder(clip.path, **crop).decode_packets(packets.clone())
                    ref = _cpu_nv12(packets, **crop)
                    torch.testing.assert_close(
                        spdl.io.to_torch(hyp).cpu(), ref, rtol=0, atol=0
                    )

    def test_flush_twice_and_reuse(self) -> None:
        """Flushing twice yields nothing more, and the decoder decodes a new
        stream after a flush."""
        clip = _make_clip(_CLIPS[0][1])
        decoder = _decoder(clip.path)
        decoder.init_buffer(8)
        for _ in range(2):
            batches = _stream(decoder, clip.path, 8)
            self.assertEqual(
                sum(b.__cuda_array_interface__["shape"][0] for b in batches), NUM_FRAMES
            )
            self.assertEqual(len(batches), (NUM_FRAMES + 7) // 8)
            self.assertEqual(list(decoder.flush()), [])

    def test_errors(self) -> None:
        """Invalid options raise `RuntimeError`, and streaming without a frame
        buffer raises `InternalError`."""
        clip = _make_clip(_CLIPS[0][1])
        chunk = next(iter(_packet_stream(spdl.io.Demuxer(clip.path), 8)))
        with self.assertRaises(RuntimeError):
            _decoder(clip.path, crop_top=-2)
        with self.assertRaises(RuntimeError):
            _decoder(clip.path, scale_height=121)
        with self.assertRaises(RuntimeError):
            decoder = _decoder(clip.path, crop_left=200, crop_right=200)
            decoder.init_buffer(8)
            list(decoder.streaming_decode_packets(chunk))
        with self.assertRaises(_libspdl.InternalError):
            list(_decoder(clip.path).streaming_decode_packets(chunk))
        with self.assertRaises(_libspdl.InternalError):
            list(_decoder(clip.path).flush())
        decoder = _decoder(clip.path)
        decoder.init_buffer(8)
        decoder.decode_packets(spdl.io.demux_video(clip.path, bsf="h264_mp4toannexb"))
        with self.assertRaises(_libspdl.InternalError):
            list(decoder.streaming_decode_packets(chunk))
