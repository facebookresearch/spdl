# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVDEC decoding of 4:4:4 streams into 4:4:4 surfaces."""

import unittest
from typing import Literal

import numpy as np
import spdl.io
import spdl.io.utils
from numpy.typing import NDArray
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, load_ref_video, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

# Odd (testsrc2 makes even sizes, so the clip is scaled), so that the output
# drops the last column and row.
_SRC_W, _SRC_H = 321, 241
_W, _H, _N = 320, 240, 10
_BSF = {"libx265": "hevc_mp4toannexb", "libx264": "h264_mp4toannexb"}


def _clip(encoder: str, pix_fmt: str) -> SrcInfo:
    params = "-x265-params log-level=error" if encoder == "libx265" else ""
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
        f"-i testsrc2=size={_W}x{_H}:rate=10 -frames:v {_N} "
        f"-vf scale={_SRC_W}:{_SRC_H},format={pix_fmt} "
        f"-c:v {encoder} {params} sample.mp4"
    )


def _yuv(src: SrcInfo, bits: int) -> NDArray[np.int32]:
    """The samples decoded by FFmpeg, cropped like the GPU output:
    ``[N, 3, H, W]``."""
    pix_fmt, dtype = ("yuv444p10le", np.uint16) if bits == 10 else ("yuv444p", np.uint8)
    yuv = load_ref_video(
        src.path,
        (_N, 3, _SRC_H, _SRC_W),
        filter_desc=f"format=pix_fmts={pix_fmt}",
        dtype=dtype,
    )
    return yuv[:, :, :_H, :_W].astype(np.int32)


def _reference_rgb(src: SrcInfo, bits: int) -> NDArray[np.int16]:
    """The samples converted to RGB (BT.601 limited range, as for untagged
    video) in floating point: planar ``[N, 3, H, W]``."""
    yuv = _yuv(src, bits) / (1 << (bits - 8))
    kr, kb = 0.299, 0.114
    kg = 1 - kr - kb
    y = (yuv[:, 0] - 16) * 255 / 219
    u = (yuv[:, 1] - 128) * 255 / 224
    v = (yuv[:, 2] - 128) * 255 / 224
    rgb = np.stack(
        [
            y + 2 * (1 - kr) * v,
            y - 2 * kb * (1 - kb) / kg * u - 2 * kr * (1 - kr) / kg * v,
            y + 2 * (1 - kb) * u,
        ],
        axis=1,
    )
    return np.clip(np.floor(rgb + 0.5), 0, 255).astype(np.int16)


def _to_numpy(buffer: "spdl.io.CUDABuffer") -> NDArray[np.uint8]:
    return spdl.io.to_torch(buffer).cpu().numpy()


def _max_diff(hyp: NDArray[np.uint8], ref: NDArray[np.int16]) -> int:
    np.testing.assert_equal(hyp.shape, ref.shape)
    return int(np.abs(hyp.astype(np.int16) - ref).max())


def _decode(
    src: SrcInfo, encoder: str, pix_fmt: Literal["nv12", "rgb", "bgr"]
) -> NDArray[np.uint8]:
    cfg = spdl.io.cuda_config(device_index=0)
    with spdl.io.cuda_video_decoders(cfg) as decoders:
        packets = spdl.io.demux_video(src.path, bsf=_BSF[encoder])
        assert packets.codec is not None
        if not decoders.supports(packets.codec):
            raise unittest.SkipTest("The GPU does not decode this stream.")
        return _to_numpy(decoders.decode(packets, pix_fmt=pix_fmt))


class TestYuv444(unittest.TestCase):
    @parameterized.expand([("yuv444p", 8), ("yuv444p10le", 10)])
    def test_rgb_matches_reference(self, pix_fmt: str, bits: int) -> None:
        """RGB from a 4:4:4 HEVC stream is within 1 of the floating-point
        conversion of the decoded samples, with the odd size cropped to even,
        and BGR has the channels of RGB in reverse order."""
        src = _clip("libx265", pix_fmt)
        ref = _reference_rgb(src, bits)
        rgb = _decode(src, "libx265", "rgb")
        self.assertLessEqual(_max_diff(rgb, ref), 1)
        bgr = _decode(src, "libx265", "bgr")
        np.testing.assert_array_equal(bgr, rgb[:, ::-1])

    def test_decode_packets_nvdec(self) -> None:
        """``decode_packets_nvdec`` decodes 4:4:4 streams too."""
        src = _clip("libx265", "yuv444p")
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            packets = spdl.io.demux_video(src.path)
            assert packets.codec is not None
            if not decoders.supports(packets.codec):
                self.skipTest("The GPU does not decode this stream.")
        buffer = spdl.io.decode_packets_nvdec(packets, device_config=cfg)
        self.assertLessEqual(_max_diff(_to_numpy(buffer), _reference_rgb(src, 8)), 1)

    @parameterized.expand([("yuv444p", 8), ("yuv444p10le", 10)])
    def test_nv12(self, pix_fmt: str, bits: int) -> None:
        """NV12 from a 4:4:4 stream holds the luma, and each chroma sample is
        the mean of a 2x2 block, rounded to 8 bits (and clamped to 255)."""
        src = _clip("libx265", pix_fmt)
        nv12 = _decode(src, "libx265", "nv12")
        self.assertEqual(nv12.shape, (_N, _H * 3 // 2, _W))
        yuv = _yuv(src, bits)
        extra = bits - 8
        half = (1 << extra) >> 1
        luma = np.minimum((yuv[:, 0] + half) >> extra, 255)
        np.testing.assert_array_equal(nv12[:, :_H], luma)
        blocks = yuv[:, 1:].reshape(_N, 2, _H // 2, 2, _W // 2, 2).sum(axis=(3, 5))
        mean = np.minimum((blocks + (2 << extra)) >> (extra + 2), 255)
        uv = nv12[:, _H:].reshape(_N, _H // 2, _W // 2, 2).transpose(0, 3, 1, 2)
        np.testing.assert_array_equal(uv, mean)

    def test_h264_444(self) -> None:
        """H.264 4:4:4 decodes on GPUs that support it, and is reported as
        unsupported on the others (``supports()`` and the error)."""
        src = _clip("libx264", "yuv444p")
        cfg = spdl.io.cuda_config(device_index=0)
        with spdl.io.cuda_video_decoders(cfg) as decoders:
            packets = spdl.io.demux_video(src.path, bsf=_BSF["libx264"])
            assert packets.codec is not None
            if not decoders.supports(packets.codec):
                with self.assertRaises(spdl.io.NvDecUnsupportedStreamError):
                    decoders.decode(packets, pix_fmt="rgb")
                return
            rgb = _to_numpy(decoders.decode(packets, pix_fmt="rgb"))
        self.assertLessEqual(_max_diff(rgb, _reference_rgb(src, 8)), 1)
