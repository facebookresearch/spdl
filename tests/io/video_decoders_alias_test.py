# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import spdl.io


class VideoDecodersAliasTest(unittest.TestCase):
    def test_earlier_names_are_aliases(self) -> None:
        """The earlier names of the GPU video decoders are the same objects as
        the new names. The Python classes load without CUDA or ROCm."""
        self.assertIs(spdl.io.CudaDecoders, spdl.io.CudaVideoDecoders)
        self.assertIs(spdl.io.cuda_decoders, spdl.io.cuda_video_decoders)
        self.assertIs(spdl.io.RocmDecoders, spdl.io.RocmVideoDecoders)
        self.assertIs(spdl.io.rocm_decoders, spdl.io.rocm_video_decoders)
