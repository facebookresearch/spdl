# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVDEC decoding of 4:2:0 streams to RGB: the chroma is interpolated as the
default CPU conversion does it (bilinear, at the stream's chroma location)."""

import unittest
from typing import Literal

import numpy as np
import spdl.io
import spdl.io.utils
import torch
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import bilinear_rgb, FFMPEG_CLI, get_sample, load_ref_video, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

_W, _H, _N = 320, 240, 10

# The luma weights of red and blue.
_KR_KB = {
    "bt601": (0.299, 0.114),
    "bt709": (0.2126, 0.0722),
    "bt2020": (0.2627, 0.0593),
}


def _clip(encoder: str, tags: str = "") -> SrcInfo:
    params = "-x265-params log-level=error" if encoder == "libx265" else ""
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
        f"-i testsrc2=size={_W}x{_H}:rate=10 -frames:v {_N} "
        f"-vf format=yuv420p10le {tags} -c:v {encoder} {params} sample.mp4"
    )


def _bt2020_clip() -> SrcInfo:
    return _clip(
        "libx265",
        "-colorspace bt2020nc -color_primaries bt2020 -color_range tv",
    )


def _reference_rgb(src: SrcInfo, matrix: str) -> NDArray[np.int16]:
    """The 10-bit samples decoded by FFmpeg, with the chroma interpolated
    bilinearly (H.265 without a chroma location: the columns cosited, the rows
    centered), converted to limited-range RGB in floating point: planar
    ``[N, 3, H, W]``."""
    size = _W * _H * 3 // 2
    yuv = load_ref_video(
        src.path,
        (_N, size),
        filter_desc="format=pix_fmts=yuv420p10le",
        dtype=np.uint16,
    )
    kr, kb = _KR_KB[matrix]
    frames = []
    for f in yuv:
        y = f[: _W * _H].reshape(_H, _W)
        uv = f[_W * _H :].reshape(2, _H // 2, _W // 2)
        rgb = bilinear_rgb([y, uv[0], uv[1]], 1, True, False, kr, kb, False, 10)
        frames.append(rgb.transpose(2, 0, 1))
    return np.stack(frames).astype(np.int16)


def _max_diff(hyp: "spdl.io.CUDABuffer | torch.Tensor", ref: NDArray[np.int16]) -> int:
    if not isinstance(hyp, torch.Tensor):
        hyp = spdl.io.to_torch(hyp)
    array = hyp.cpu().numpy().astype(np.int16)
    np.testing.assert_equal(array.shape, ref.shape)
    return int(np.abs(array - ref).max())


class TestNvdec10Bit(unittest.TestCase):
    def test_rgb_interpolates_chroma(self) -> None:
        """RGB from a 10-bit HEVC stream is within 1 of the bilinear reference
        on every output path, with the matrix of the stream's tags."""
        src = _bt2020_clip()
        ref = _reference_rgb(src, "bt2020")
        bsf = "hevc_mp4toannexb"
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            packets = spdl.io.demux_video(src.path, bsf=bsf)
            self.assertLessEqual(
                _max_diff(decoders.decode(packets, pix_fmt="rgb"), ref), 1
            )
            packets = spdl.io.demux_video(src.path, bsf=bsf)
            codec = spdl.io.Demuxer(src.path).video_codec
            chunks = list(decoders._streaming_decode(codec, [packets], pix_fmt="rgb"))
            stream = torch.cat([spdl.io.to_torch(c) for c in chunks])
            self.assertLessEqual(_max_diff(stream, ref), 1)
        buffer = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(src.path), device_config=cfg
        )
        self.assertLessEqual(_max_diff(buffer, ref), 1)

    @parameterized.expand(
        [
            (
                "hevc_10bit",
                "libx265",
                "yuv420p10le",
                "-colorspace bt2020nc -color_range tv",
            ),
            ("h264_8bit", "libx264", "yuv420p", "-colorspace bt709 -color_range tv"),
            (
                "h264_8bit_jpeg",
                "libx264",
                "yuvj420p",
                "-colorspace smpte170m -color_range pc",
            ),
            (
                "h264_8bit_center",
                "libx264",
                "yuv420p",
                "-chroma_sample_location center",
            ),
        ]
    )
    def test_rgb_equals_cpu_decoding(
        self, _: str, encoder: str, pix_fmt: str, tags: str
    ) -> None:
        """RGB is the same as SPDL's default CPU decoding, which interpolates
        the chroma at the same chroma location with the same arithmetic, for
        10-bit and 8-bit streams (the reference JPEG decoder's arithmetic for
        full-range BT.601)."""
        params = "-x265-params log-level=error" if encoder == "libx265" else ""
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            f"-i testsrc2=size={_W}x{_H}:rate=10 -frames:v {_N} "
            f"-vf format={pix_fmt} {tags} -c:v {encoder} {params} sample.mp4"
        )
        bsf = "hevc_mp4toannexb" if encoder == "libx265" else "h264_mp4toannexb"
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            gpu = decoders.decode(spdl.io.demux_video(src.path, bsf=bsf), pix_fmt="rgb")
        cpu = spdl.io.to_numpy(spdl.io.load_video(src.path))
        np.testing.assert_array_equal(
            spdl.io.to_torch(gpu).cpu().numpy().transpose(0, 2, 3, 1), cpu
        )

    def test_bgr_reverses_rgb(self) -> None:
        """BGR has the channels of RGB in reverse order."""
        src = _bt2020_clip()
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            rgb = decoders.decode(
                spdl.io.demux_video(src.path, bsf="hevc_mp4toannexb"), pix_fmt="rgb"
            )
            bgr = decoders.decode(
                spdl.io.demux_video(src.path, bsf="hevc_mp4toannexb"), pix_fmt="bgr"
            )
        torch.testing.assert_close(
            spdl.io.to_torch(bgr), spdl.io.to_torch(rgb).flip(1), rtol=0, atol=0
        )

    def test_nv12_rounds_samples(self) -> None:
        """NV12 from a 10-bit stream holds each sample rounded to 8 bits."""
        src = _bt2020_clip()
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            nv12 = decoders.decode(
                spdl.io.demux_video(src.path, bsf="hevc_mp4toannexb")
            )
        yuv = load_ref_video(
            src.path,
            (_N, _H * 3 // 2, _W),
            filter_desc="format=pix_fmts=p010le",
            dtype=np.uint16,
        ).astype(np.int32)
        expected = np.minimum(((yuv >> 6) + 2) >> 2, 255).astype(np.uint8)
        np.testing.assert_array_equal(spdl.io.to_torch(nv12).cpu().numpy(), expected)

    @parameterized.expand([("bt709",), ("bt601",)])
    def test_explicit_matrix(self, matrix: Literal["bt709", "bt601"]) -> None:
        """An explicit matrix overrides the stream's tags."""
        src = _bt2020_clip()
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            buffer = decoders.decode(
                spdl.io.demux_video(src.path, bsf="hevc_mp4toannexb"),
                pix_fmt="rgb",
                color_matrix=matrix,
            )
        self.assertLessEqual(_max_diff(buffer, _reference_rgb(src, matrix)), 1)

    def test_h264_high10(self) -> None:
        """H.264 High 10 decodes the same way on GPUs that support it, and is
        reported as unsupported on the others."""
        src = _clip("libx264")
        bsf = "h264_mp4toannexb"
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            packets = spdl.io.demux_video(src.path, bsf=bsf)
            assert packets.codec is not None
            if not decoders.supports(packets.codec):
                with self.assertRaises(spdl.io.NvDecUnsupportedStreamError):
                    decoders.decode(packets, pix_fmt="rgb")
                return
            buffer = decoders.decode(packets, pix_fmt="rgb")
        self.assertLessEqual(_max_diff(buffer, _reference_rgb(src, "bt601")), 1)
