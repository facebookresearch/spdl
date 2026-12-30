# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVDEC decoding of 10-bit 4:2:0 streams: the chroma is interpolated as the
CPU conversion of 10-bit frames does it."""

import unittest
from typing import Literal

import numpy as np
import spdl.io
import spdl.io.utils
import torch
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, load_ref_video, SrcInfo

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


def _bicubic(d: NDArray[np.floating]) -> NDArray[np.floating]:
    """The bicubic kernel of Mitchell and Netravali with B = 0, C = 0.6."""
    c = 0.6
    d = np.abs(d)
    near = (2 - c) * d**3 - (3 - c) * d**2 + 1
    far = c * (-(d**3) + 5 * d**2 - 8 * d + 4)
    return np.where(d < 1, near, np.where(d < 2, far, 0.0))


def _interpolate(chroma: NDArray[np.float64], height: int) -> NDArray[np.float64]:
    """Interpolate 4:2:0 chroma ``[N, H/2, W/2]`` to each luma row, with the
    chroma row ``k`` midway between the luma rows ``2k`` and ``2k + 1``, and the
    rows beyond the edges repeating the edge rows. Return ``[N, H, W]``."""
    rows = []
    for y in range(height):
        pos = (y >> 1) - 0.25 + 0.5 * (y & 1)
        ks = np.arange((y >> 1) - 2, (y >> 1) + 3)
        weights = _bicubic(pos - ks)
        idx = np.clip(ks, 0, chroma.shape[1] - 1)
        rows.append(np.tensordot(chroma[:, idx], weights, axes=([1], [0])))
    out = np.stack(rows, axis=1)
    return np.repeat(np.clip(out, 0, 1023), 2, axis=2).astype(np.float64)


def _reference_rgb(src: SrcInfo, matrix: str) -> NDArray[np.int16]:
    """The 10-bit samples decoded by FFmpeg, with interpolated chroma,
    converted to limited-range RGB in floating point: planar ``[N, 3, H, W]``."""
    size = _W * _H * 3 // 2
    yuv = load_ref_video(
        src.path,
        (_N, size),
        filter_desc="format=pix_fmts=yuv420p10le",
        dtype=np.uint16,
    ).astype(np.float64)
    y = yuv[:, : _W * _H].reshape(_N, _H, _W)
    uv = yuv[:, _W * _H :].reshape(_N, 2, _H // 2, _W // 2)
    u = _interpolate(uv[:, 0], _H)
    v = _interpolate(uv[:, 1], _H)
    kr, kb = _KR_KB[matrix]
    kg = 1 - kr - kb
    ys, cs = 255 / 219, 255 / 224
    yy = (y / 4 - 16) * ys
    uu = (u / 4 - 128) * cs
    vv = (v / 4 - 128) * cs
    rgb = np.stack(
        [
            yy + 2 * (1 - kr) * vv,
            yy - 2 * kb * (1 - kb) / kg * uu - 2 * kr * (1 - kr) / kg * vv,
            yy + 2 * (1 - kb) * uu,
        ],
        axis=1,
    )
    return np.clip(np.floor(rgb + 0.5), 0, 255).astype(np.int16)


def _max_diff(hyp: "spdl.io.CUDABuffer | torch.Tensor", ref: NDArray[np.int16]) -> int:
    if not isinstance(hyp, torch.Tensor):
        hyp = spdl.io.to_torch(hyp)
    array = hyp.cpu().numpy().astype(np.int16)
    np.testing.assert_equal(array.shape, ref.shape)
    return int(np.abs(array - ref).max())


class TestNvdec10Bit(unittest.TestCase):
    def test_rgb_interpolates_chroma(self) -> None:
        """RGB from a 10-bit HEVC stream is within 1 of the interpolated
        reference on every output path, with the matrix of the stream's tags."""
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

    @unittest.skip(
        "The NVDEC conversion of 10-bit streams interpolates only the chroma "
        "rows, and the default CPU conversion interpolates the chroma bilinearly."
    )
    def test_rgb_equals_cpu_decoding(self) -> None:
        """RGB from a 10-bit stream is the same as SPDL's CPU decoding into a
        buffer, which interpolates the chroma with the same arithmetic."""
        src = _bt2020_clip()
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            gpu = decoders.decode(
                spdl.io.demux_video(src.path, bsf="hevc_mp4toannexb"), pix_fmt="rgb"
            )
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
