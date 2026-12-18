# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`spdl.io` resolves the functions of its submodules once."""

import unittest

import spdl.io
from spdl.io import _composite, _convert, _preprocessing


class ModuleAttributeTest(unittest.TestCase):
    def test_resolved_once(self) -> None:
        """A function is the one of its submodule, and is then found in the
        namespace of `spdl.io`."""
        cases = [
            ("load_image", _composite.load_image),
            ("to_torch", _convert.to_torch),
            ("get_video_filter_desc", _preprocessing.get_video_filter_desc),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertIs(getattr(spdl.io, name), expected)
                self.assertIs(vars(spdl.io)[name], expected)
                self.assertIs(getattr(spdl.io, name), expected)

    def test_all_names_resolve(self) -> None:
        """Every name of `__all__` resolves, and `dir` is unchanged."""
        before = dir(spdl.io)
        for name in spdl.io.__all__:
            with self.subTest(name=name):
                self.assertIsNotNone(getattr(spdl.io, name))
        self.assertEqual(dir(spdl.io), before)

    def test_unknown_name(self) -> None:
        """An unknown name raises `AttributeError`, and is not cached."""
        name = "no_such_function"
        with self.assertRaises(AttributeError):
            getattr(spdl.io, name)
        self.assertNotIn(name, vars(spdl.io))
