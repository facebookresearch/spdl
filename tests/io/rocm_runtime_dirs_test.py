# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import spdl.io.lib


class RocmRuntimeDirsTest(unittest.TestCase):
    def test_wheel_discovery_uses_only_installed_sdk_directories(self) -> None:
        """Use installed SDK packages in order, without unpacking archives."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            site = root / "site-packages"
            names = ["_rocm_sdk_core_a", "_rocm_sdk_core_z"]
            for name in names:
                package = site / name
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("raise AssertionError\n")
            archive = root / "runtime.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("_rocm_sdk_core_archive/__init__.py", "")
                bundle.writestr("_rocm_sdk_core_archive/lib/librocdecode.so.1", "test")
            paths = [str(site), str(archive)]
            modules = list(pkgutil.iter_modules(paths))
            modules.reverse()
            cache = root / "cache"
            cache.mkdir()

            with (
                mock.patch.object(sys, "path", paths + sys.path),
                mock.patch.dict(sys.modules, {"spdl.io.lib.fb": None}),
                mock.patch.object(pkgutil, "iter_modules", return_value=modules),
                mock.patch.object(tempfile, "gettempdir", return_value=str(cache)),
            ):
                va, rocdecode = spdl.io.lib._rocm_runtime_dirs()

            self.assertEqual(
                va, [str(site / name / "lib/rocm_sysdeps/lib") for name in names]
            )
            self.assertEqual(rocdecode, [str(site / name / "lib") for name in names])
            self.assertEqual(list(cache.iterdir()), [])
