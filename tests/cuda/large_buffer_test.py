# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import spdl.io
import spdl.io.utils

if not spdl.io.utils.built_with_cuda():
    raise unittest.SkipTest("SPDL is not compiled with CUDA support")


class TestLargeBuffer(unittest.TestCase):
    def test_default_allocator_over_2gb(self) -> None:
        """The default allocator allocates buffers larger than 2 GB."""
        import numpy as np

        size = (1 << 31) + (1 << 20)
        src = np.ones(size, dtype=np.uint8)
        cfg = spdl.io.cuda_config(device_index=0)
        buffer = spdl.io.transfer_buffer(src, device_config=cfg)
        self.assertEqual(buffer.__cuda_array_interface__["shape"], (size,))
        back = np.asarray(spdl.io.transfer_buffer_cpu(buffer))
        self.assertEqual(int(back[-1]), 1)
