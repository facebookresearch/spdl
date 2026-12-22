# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
import torch
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

# name, size, ffmpeg encoding options, bitstream filter, crop that leaves an
# odd size (right, bottom)
_CLIPS: list[tuple[str, tuple[int, int], str, str | None, tuple[int, int]]] = [
    (
        "vp9_1279x719",
        (1279, 719),
        "-c:v libvpx-vp9 -deadline realtime sample.webm",
        None,
        (0, 0),
    ),
    (
        "vp9_853x481",
        (853, 481),
        "-c:v libvpx-vp9 -deadline realtime sample.webm",
        None,
        (0, 0),
    ),
    (
        "h264_1280x720",
        (1280, 720),
        "-c:v libx264 -bf 2 sample.mp4",
        "h264_mp4toannexb",
        (1, 1),
    ),
    (
        "hevc_854x480",
        (854, 480),
        "-c:v libx265 -x265-params bframes=2:log-level=error sample.mp4",
        "hevc_mp4toannexb",
        (1, 1),
    ),
]

_NUM_FRAMES = 12


def _make_clip(size: tuple[int, int], encode: str) -> SrcInfo:
    w, h = size
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i "
        f"testsrc2=size=1280x720:rate=30,format=rgb24,scale={w}:{h} "
        f"-pix_fmt yuv420p -frames:v {_NUM_FRAMES} {encode}"
    )


def _cpu_nv12(path: str, width: int, height: int) -> torch.Tensor:
    """NV12 of the top-left ``width`` x ``height`` (even) of CPU decoding."""
    planes = []
    for plane in ("y", "u", "v"):
        frames = spdl.io.decode_packets(
            spdl.io.demux_video(path), filter_desc=f"extractplanes={plane}"
        )
        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        # Gray frames have a channel axis of 1.
        planes.append(
            array.reshape(array.shape[0], *(d for d in array.shape[1:] if d > 1))
        )
    y, u, v = planes
    uv = np.stack(
        [u[:, : height // 2, : width // 2], v[:, : height // 2, : width // 2]],
        axis=-1,
    ).reshape(y.shape[0], height // 2, width)
    return torch.from_numpy(np.concatenate([y[:, :height, :width], uv], axis=1))


def _even(v: int) -> int:
    return v - v % 2


class TestOddSize(unittest.TestCase):
    """An odd output size is cropped to even (default) or raises."""

    def _check_nv12(self, frames: torch.Tensor, src: SrcInfo, w: int, h: int) -> None:
        hyp = frames.cpu()
        self.assertEqual(tuple(hyp.shape), (_NUM_FRAMES, h * 3 // 2, w))
        self.assertTrue(torch.equal(hyp, _cpu_nv12(src.path, w, h)))

    def _packets(self, src: SrcInfo, bsf: str | None) -> spdl.io.VideoPackets:
        return spdl.io.demux_video(src.path, bsf=bsf)

    def _codec(self, src: SrcInfo) -> spdl.io.VideoCodec:
        return spdl.io.Demuxer(src.path).video_codec

    @parameterized.expand([(c[0], c) for c in _CLIPS])
    def test_crop(self, _: str, clip: tuple) -> None:
        """With ``odd_size="crop"`` (the default), each API outputs the even
        part of the frame, equal to CPU decoding."""
        _, (width, height), encode, bsf, (right, bottom) = clip
        src = _make_clip((width, height), encode)
        crop = {"crop_right": right, "crop_bottom": bottom}
        w, h = _even(width - right), _even(height - bottom)
        cfg = spdl.io.cuda_config(device_index=0)

        with spdl.io.cuda_video_decoders(cfg) as decoders:
            buffer = decoders.decode(self._packets(src, bsf), **crop)
            self._check_nv12(spdl.io.to_torch(buffer), src, w, h)
            buffer = decoders.decode_future(
                self._packets(src, bsf), odd_size="crop", **crop
            ).result()
            self._check_nv12(spdl.io.to_torch(buffer), src, w, h)
            chunks = list(
                decoders._streaming_decode(
                    self._codec(src), [self._packets(src, bsf)], **crop
                )
            )
            self._check_nv12(_cat(chunks), src, w, h)

        decoder = spdl.io.nvdec_decoder(cfg, self._codec(src), **crop)
        buffer = decoder.decode_packets(self._packets(src, bsf))
        self._check_nv12(spdl.io.to_torch(buffer), src, w, h)

        batches = spdl.io.streaming_load_video_nvdec(
            src.path, cfg, num_frames=5, post_processing_params=crop
        )
        self._check_nv12(_cat(list(batches)), src, w, h)

        rgb = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(src.path), device_config=cfg, **crop
        )
        self.assertEqual(tuple(spdl.io.to_torch(rgb).shape), (_NUM_FRAMES, 3, h, w))

    @parameterized.expand([(c[0], c) for c in _CLIPS])
    def test_error(self, _: str, clip: tuple) -> None:
        """With ``odd_size="error"``, each API raises for an odd size."""
        _, (width, height), encode, bsf, (right, bottom) = clip
        src = _make_clip((width, height), encode)
        opts: dict[str, Any] = {
            "crop_right": right,
            "crop_bottom": bottom,
            "odd_size": "error",
        }
        cfg = spdl.io.cuda_config(device_index=0)

        with spdl.io.cuda_video_decoders(cfg) as decoders:
            with self.assertRaisesRegex(ValueError, "is odd"):
                decoders.decode(self._packets(src, bsf), **opts)
            with self.assertRaisesRegex(ValueError, "is odd"):
                list(
                    decoders._streaming_decode(
                        self._codec(src), [self._packets(src, bsf)], **opts
                    )
                )
        with self.assertRaisesRegex(RuntimeError, "is odd"):
            decoder = spdl.io.nvdec_decoder(cfg, self._codec(src), **opts)
            decoder.decode_packets(self._packets(src, bsf))
        with self.assertRaisesRegex(RuntimeError, "is odd"):
            list(
                spdl.io.streaming_load_video_nvdec(
                    src.path, cfg, num_frames=5, post_processing_params=opts
                )
            )
        with self.assertRaisesRegex(RuntimeError, "is odd"):
            spdl.io.decode_packets_nvdec(
                spdl.io.demux_video(src.path), device_config=cfg, **opts
            )

    def test_explicit_odd_scale_raises(self) -> None:
        """An explicit odd scale raises with either ``odd_size``."""
        _, size, encode, bsf, _ = _CLIPS[2]
        src = _make_clip(size, encode)
        cfg = spdl.io.cuda_config(device_index=0)
        for odd_size in ("crop", "error"):
            with self.subTest(odd_size=odd_size):
                opts: dict[str, Any] = {
                    "scale_width": 225,
                    "scale_height": 128,
                    "odd_size": odd_size,
                }
                with spdl.io.cuda_video_decoders(cfg) as decoders:
                    with self.assertRaises(ValueError):
                        decoders.decode(self._packets(src, bsf), **opts)
                with self.assertRaises(RuntimeError):
                    spdl.io.decode_packets_nvdec(
                        spdl.io.demux_video(src.path), device_config=cfg, **opts
                    )

    def test_invalid_odd_size(self) -> None:
        """An unknown ``odd_size`` raises."""
        _, size, encode, bsf, _ = _CLIPS[2]
        src = _make_clip(size, encode)
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            with self.assertRaises(ValueError):
                decoders.decode(
                    self._packets(src, bsf),
                    odd_size="pad",  # pyrefly: ignore[bad-argument-type]
                )
        with self.assertRaises(ValueError):
            spdl.io.decode_packets_nvdec(
                spdl.io.demux_video(src.path), device_config=cfg, odd_size="pad"
            )


def _cat(buffers: list[spdl.io.CUDABuffer]) -> torch.Tensor:
    """The frames of ``buffers`` in one tensor (to compare streams)."""
    return torch.cat([spdl.io.to_torch(b) for b in buffers])
