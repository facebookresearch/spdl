# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`spdl.io.utils.get_rocm_decoder_caps` reports what the video decoder of an
AMD GPU supports, and agrees with `RocmVideoDecoders.supports`."""

import unittest

import spdl.io
import spdl.io.utils

from ..fixture import FFMPEG_CLI, get_sample

if not spdl.io.utils.built_with_rocm():
    raise unittest.SkipTest("SPDL is not compiled with ROCm support")


class RocmDecoderCapsTest(unittest.TestCase):
    def test_records(self) -> None:
        """There is one 4:2:0 record for each codec and bit depth, and 8-bit
        H.264 is supported."""
        caps = spdl.io.utils.get_rocm_decoder_caps(0)
        keys = [(c.codec, c.chroma_format, c.bit_depth) for c in caps]
        self.assertEqual(
            sorted(keys),
            sorted(
                (codec, "4:2:0", depth)
                for codec in ("h264", "hevc", "vp9", "av1")
                for depth in (8, 10)
            ),
        )
        by_key = dict(zip(keys, caps))
        h264 = by_key[("h264", "4:2:0", 8)]
        self.assertTrue(h264.supported)
        self.assertTrue(h264.spdl_supported)
        self.assertFalse(by_key[("h264", "4:2:0", 10)].spdl_supported)
        self.assertGreater(h264.num_engines, 0)
        for c in caps:
            self.assertIsNone(c.min_width)
            self.assertIsNone(c.max_macroblocks)
            self.assertEqual(
                c.output_formats, ("NV12" if c.bit_depth == 8 else "P010",)
            )
        self.assertIn("h264 4:2:0 8-bit: SPDL uses it", str(h264))

    def test_agrees_with_supports(self) -> None:
        """For a stream within the size limits, `spdl_supported` is what
        `RocmVideoDecoders.supports` returns."""
        caps = {
            (c.codec, c.bit_depth): c for c in spdl.io.utils.get_rocm_decoder_caps(0)
        }
        decoders = spdl.io.rocm_video_decoders(spdl.io.rocm_config(device_index=0))
        try:
            for encoder, pix_fmt, key in [
                ("libx264", "yuv420p", ("h264", 8)),
                ("libx264", "yuv420p10le", ("h264", 10)),
                ("libx265", "yuv420p10le", ("hevc", 10)),
            ]:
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
        finally:
            decoders.shutdown()
