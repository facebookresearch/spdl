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


def _src(size: str) -> str:
    return (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
        f"-i testsrc2=size={size}:rate=10 -frames:v 10"
    )


def _x264(size: str, scale: str, tags: str, pix_fmt: str = "yuv420p") -> str:
    return f"{_src(size)} -vf {scale}format={pix_fmt} {tags} -c:v libx264 sample.mp4"


# name -> (ffmpeg command, bitstream filter, the matrix and range of "auto")
CLIPS: dict[str, tuple[str, str, tuple[str, str]]] = {
    "bt601_limited": (
        _x264(
            "320x240",
            "scale=out_color_matrix=bt601:out_range=tv,",
            "-colorspace smpte170m -color_range tv",
        ),
        "h264_mp4toannexb",
        ("bt601", "tv"),
    ),
    "bt709_limited": (
        _x264(
            "320x240",
            "scale=out_color_matrix=bt709:out_range=tv,",
            "-colorspace bt709 -color_range tv",
        ),
        "h264_mp4toannexb",
        ("bt709", "tv"),
    ),
    "bt601_full": (
        _x264(
            "320x240",
            "scale=out_color_matrix=bt601:out_range=pc,",
            "-colorspace smpte170m -color_range pc",
            "yuvj420p",
        ),
        "h264_mp4toannexb",
        ("bt601", "pc"),
    ),
    # Untagged: BT.601 limited range, like FFmpeg, whatever the size.
    "untagged_sd": (_x264("320x240", "", ""), "h264_mp4toannexb", ("bt601", "tv")),
    "untagged_hd": (
        _x264("1280x720", "", ""),
        "h264_mp4toannexb",
        ("bt601", "tv"),
    ),
    "hevc_10bit_bt2020": (
        f"{_src('320x240')} "
        "-vf scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le "
        "-colorspace bt2020nc -color_primaries bt2020 -color_range tv "
        "-c:v libx265 -x265-params log-level=error sample.mp4",
        "hevc_mp4toannexb",
        ("bt2020", "tv"),
    ),
}

# The largest difference from FFmpeg's conversion (rounding). For 10-bit
# video, NVDEC's 8-bit samples also differ by 1 from FFmpeg's, which the
# matrix amplifies.
_TOLERANCE = 2
_TOLERANCE_10BIT = 5


def _cpu_rgb(src: SrcInfo, matrix: str, range_: str) -> torch.Tensor:
    """FFmpeg's RGB, planar ``[N, 3, H, W]``, converted from 8-bit samples
    like the GPU output (NVDEC outputs 10-bit video as 8-bit NV12).

    The conversion to 8 bits keeps the matrix and range explicitly: the
    filter graph's source is untagged, and from FFmpeg 8, its automatic
    conversion also converts tagged frames to the untagged colorspace."""
    color = f"in_color_matrix={matrix}:in_range={range_}"
    keep = f"{color}:out_color_matrix={matrix}:out_range={range_}"
    frames = spdl.io.decode_packets(
        spdl.io.demux_video(src.path),
        filter_desc=(
            f"scale={keep},format=pix_fmts=yuv420p|yuvj420p,"
            f"scale={color},format=pix_fmts=rgb24"
        ),
    )
    array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
    return torch.from_numpy(np.ascontiguousarray(array.transpose(0, 3, 1, 2)))


class TestColorConversion(unittest.TestCase):
    """The RGB output follows the stream's color tags (``"auto"``), or the
    given matrix and range, and matches FFmpeg's conversion."""

    def _assert_close(
        self,
        frames: "spdl.io.CUDABuffer | torch.Tensor",
        ref: torch.Tensor,
        tolerance: int = _TOLERANCE,
    ) -> None:
        if not isinstance(frames, torch.Tensor):
            frames = spdl.io.to_torch(frames)
        hyp = frames.cpu().to(torch.int16)
        self.assertEqual(hyp.shape, ref.shape)
        diff = (hyp - ref.to(torch.int16)).abs()
        self.assertLessEqual(int(diff.max()), tolerance)

    @parameterized.expand(list(CLIPS))
    def test_auto_follows_tags(self, name: str) -> None:
        """``"auto"`` uses the stream's tags, BT.601 limited when untagged, on
        every RGB output path."""
        cmd, bsf, (matrix, range_) = CLIPS[name]
        src = get_sample(cmd)
        ref = _cpu_rgb(src, matrix, range_)
        tol = _TOLERANCE_10BIT if "10bit" in name else _TOLERANCE
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_decoders(cfg) as decoders:
            packets = spdl.io.demux_video(src.path, bsf=bsf)
            self._assert_close(decoders.decode(packets, pix_fmt="rgb"), ref, tol)
            packets = spdl.io.demux_video(src.path, bsf=bsf)
            codec = spdl.io.Demuxer(src.path).video_codec
            chunks = list(decoders._streaming_decode(codec, [packets], pix_fmt="rgb"))
            stream = torch.cat([spdl.io.to_torch(c) for c in chunks])
            self._assert_close(stream, ref, tol)
        buffer = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(src.path), device_config=cfg
        )
        self._assert_close(buffer, ref, tol)

    @parameterized.expand(
        [
            ("untagged_sd", "bt709", "limited", "bt709", "tv"),
            ("bt709_limited", "bt601", "full", "bt601", "pc"),
            ("bt601_limited", "bt2020", "auto", "bt2020", "tv"),
        ]
    )
    def test_explicit_overrides_tags(
        self, name: str, matrix: str, range_: str, ref_matrix: str, ref_range: str
    ) -> None:
        """An explicit matrix or range overrides the stream's tags."""
        cmd, bsf, _ = CLIPS[name]
        src = get_sample(cmd)
        ref = _cpu_rgb(src, ref_matrix, ref_range)
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_decoders(cfg) as decoders:
            buffer = decoders.decode(
                spdl.io.demux_video(src.path, bsf=bsf),
                pix_fmt="rgb",
                color_matrix=matrix,  # pyrefly: ignore[bad-argument-type]
                color_range=range_,  # pyrefly: ignore[bad-argument-type]
            )
        self._assert_close(buffer, ref)

    def test_nv12_to_rgb(self) -> None:
        """``nv12_to_rgb`` converts with the given matrix and range (BT.709
        limited by default)."""
        cmd, bsf, _ = CLIPS["untagged_sd"]
        src = get_sample(cmd)
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_decoders(cfg) as decoders:
            nv12 = decoders.decode(spdl.io.demux_video(src.path, bsf=bsf))
        cases: list[tuple[dict[str, Any], tuple[str, str]]] = [
            ({}, ("bt709", "tv")),
            ({"color_matrix": "bt601"}, ("bt601", "tv")),
            ({"color_matrix": "bt2020", "color_range": "full"}, ("bt2020", "pc")),
        ]
        for kwargs, ref in cases:
            with self.subTest(kwargs=kwargs):
                rgb = spdl.io.nv12_to_rgb(nv12, device_config=cfg, sync=True, **kwargs)
                self._assert_close(rgb, _cpu_rgb(src, *ref))

    def test_nv12_to_rgb_coeff(self) -> None:
        """The deprecated ``coeff`` warns, converts with its matrix, and cannot
        be combined with ``color_matrix`` or ``color_range``."""
        cmd, bsf, _ = CLIPS["untagged_sd"]
        src = get_sample(cmd)
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_decoders(cfg) as decoders:
            nv12 = decoders.decode(spdl.io.demux_video(src.path, bsf=bsf))
        with self.assertWarns(DeprecationWarning):
            rgb = spdl.io.nv12_to_rgb(nv12, device_config=cfg, sync=True, coeff=6)
        self._assert_close(rgb, _cpu_rgb(src, "bt601", "tv"))
        with self.assertRaises(ValueError):
            spdl.io.nv12_to_rgb(nv12, device_config=cfg, coeff=6, color_matrix="bt709")
        with self.assertRaises(ValueError):
            spdl.io.nv12_to_rgb(nv12, device_config=cfg, coeff=6, color_range="full")

    def test_unknown_values_raise(self) -> None:
        """Unknown matrix and range values raise ``ValueError``."""
        cmd, bsf, _ = CLIPS["untagged_sd"]
        src = get_sample(cmd)
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_decoders(cfg) as decoders:
            for kwargs in ({"color_matrix": "bt470"}, {"color_range": "tv"}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    decoders.decode(
                        spdl.io.demux_video(src.path, bsf=bsf),
                        pix_fmt="rgb",
                        **kwargs,  # pyrefly: ignore[bad-argument-type]
                    )
            nv12 = decoders.decode(spdl.io.demux_video(src.path, bsf=bsf))
        with self.assertRaises(ValueError):
            spdl.io.decode_packets_nvdec(
                spdl.io.demux_video(src.path), device_config=cfg, color_matrix="x"
            )
        invalid: list[dict[str, Any]] = [{"color_matrix": "auto"}, {"coeff": 4}]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                spdl.io.nv12_to_rgb(nv12, device_config=cfg, **kwargs)
