# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`spdl.io.utils.get_nvjpeg_caps` reports what the JPEG decoding of the GPU
uses, and agrees with `CudaJpegDecoders`."""

import unittest

import spdl.io
import spdl.io.utils

if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")

DEFAULT_CUDA = 0


class NvJpegCapsTest(unittest.TestCase):
    def test_agrees_with_decoders(self) -> None:
        """The hardware and the default backend are those of the decoders."""
        caps = spdl.io.utils.get_nvjpeg_caps(DEFAULT_CUDA)
        config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        decoders = spdl.io.cuda_jpeg_decoders(config)
        self.assertEqual(caps.hardware_available, decoders.has_hardware)
        self.assertEqual(caps.default_backend, decoders.backend)

    def test_hardware_inputs(self) -> None:
        """With hardware decoders, baseline 4:2:0 images go to them; without,
        nothing does."""
        caps = spdl.io.utils.get_nvjpeg_caps(DEFAULT_CUDA)
        if not caps.hardware_available:
            self.assertEqual(caps.hardware_inputs, ())
            self.assertIsNone(caps.num_engines)
            return
        self.assertIn(("baseline", "4:2:0"), caps.hardware_inputs)
        assert caps.num_engines is not None
        self.assertGreater(caps.num_engines, 0)
        for encoding, subsampling in caps.hardware_inputs:
            self.assertIn(encoding, ("baseline", "progressive"))
            self.assertIn(
                subsampling, ("4:4:4", "4:2:2", "4:2:0", "4:4:0", "4:1:1", "gray")
            )
        self.assertIn("baseline 4:2:0", str(caps))

    def test_cached(self) -> None:
        """The second call returns the same result."""
        self.assertEqual(
            spdl.io.utils.get_nvjpeg_caps(DEFAULT_CUDA),
            spdl.io.utils.get_nvjpeg_caps(DEFAULT_CUDA),
        )
