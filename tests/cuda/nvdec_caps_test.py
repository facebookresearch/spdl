# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`spdl.io.utils.get_nvdec_caps` reports what NVDEC supports, and agrees with
`CudaVideoDecoders.supports`."""

import unittest

import spdl.io
import spdl.io.utils

from ..fixture import FFMPEG_CLI, get_sample

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

DEFAULT_CUDA = 0


class NvDecCapsTest(unittest.TestCase):
    def test_records(self) -> None:
        """There is one record for each codec, chroma format and bit depth, and
        8-bit 4:2:0 H.264 is supported."""
        caps = spdl.io.utils.get_nvdec_caps(DEFAULT_CUDA)
        keys = {(c.codec, c.chroma_format, c.bit_depth) for c in caps}
        self.assertEqual(len(keys), len(caps))
        self.assertEqual({c.bit_depth for c in caps}, {8, 10, 12})
        h264 = next(
            c
            for c in caps
            if (c.codec, c.chroma_format, c.bit_depth) == ("h264", "4:2:0", 8)
        )
        self.assertTrue(h264.spdl_supported)
        self.assertGreater(h264.num_engines, 0)
        self.assertIn("NV12", h264.output_formats)
        for c in caps:
            if c.spdl_supported:
                self.assertTrue(c.supported, str(c))
            if c.supported:
                assert c.min_width is not None and c.min_height is not None
                assert c.max_width is not None and c.max_height is not None
                assert c.max_macroblocks is not None
                self.assertLessEqual(c.min_width, c.max_width, str(c))
                self.assertLessEqual(c.min_height, c.max_height, str(c))
                self.assertGreater(c.max_macroblocks, 0, str(c))
                self.assertTrue(c.output_formats, str(c))
        self.assertIn("h264 4:2:0 8-bit: SPDL uses it", str(h264))

    def test_agrees_with_supports(self) -> None:
        """For a stream within the size limits, `spdl_supported` is what
        `CudaVideoDecoders.supports` returns."""
        caps = {
            (c.codec, c.chroma_format, c.bit_depth): c
            for c in spdl.io.utils.get_nvdec_caps(DEFAULT_CUDA)
        }
        cases = [
            ("libx264", "yuv420p", ("h264", "4:2:0", 8)),
            ("libx264", "yuv444p", ("h264", "4:4:4", 8)),
            ("libx265", "yuv420p10le", ("hevc", "4:2:0", 10)),
        ]
        config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        with spdl.io.cuda_video_decoders(config) as decoders:
            for encoder, pix_fmt, key in cases:
                with self.subTest(key=key):
                    params = (
                        "-x265-params log-level=error" if encoder == "libx265" else ""
                    )
                    src = get_sample(
                        f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
                        "-i testsrc2=size=320x240:rate=10 -frames:v 2 "
                        f"-pix_fmt {pix_fmt} -c:v {encoder} {params} sample.mp4"
                    )
                    packets = spdl.io.demux_video(src.path)
                    assert packets.codec is not None
                    self.assertEqual(
                        decoders.supports(packets.codec), caps[key].spdl_supported
                    )

    def test_codec_names(self) -> None:
        """The codec names are the names of the codecs of demuxed packets."""
        src = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            "-i testsrc2=size=320x240:rate=10 -frames:v 2 "
            "-pix_fmt yuv420p -c:v libx264 sample.mp4"
        )
        packets = spdl.io.demux_video(src.path)
        assert packets.codec is not None
        names = {c.codec for c in spdl.io.utils.get_nvdec_caps(DEFAULT_CUDA)}
        self.assertIn(packets.codec.name, names)
