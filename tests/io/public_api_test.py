# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import spdl.io


class PublicApiTest(unittest.TestCase):
    def test_all_names_resolve(self) -> None:
        """Every name in `spdl.io.__all__` resolves, also where an optional
        extension (CUDA, ROCm) is not built, so that `from spdl.io import *`
        and tools that walk `__all__` work."""
        for name in spdl.io.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(spdl.io, name))

    def test_rocm_error_is_catchable(self) -> None:
        """`RocDecUnsupportedStreamError` can be used in an `except` clause
        whether or not SPDL is built with ROCm."""
        self.assertTrue(issubclass(spdl.io.RocDecUnsupportedStreamError, Exception))
