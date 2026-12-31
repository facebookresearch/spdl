# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import os
import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import spdl.io.lib
from parameterized import parameterized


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


class PreloadHipRuntimeOtherPlatformsTest(unittest.TestCase):
    @parameterized.expand([("windows", "win32"), ("macos", "darwin")])
    def test_does_nothing(self, _: str, platform: str) -> None:
        """Off Linux, the preload loads nothing and uses no POSIX-only API."""
        rocm_sdk = mock.MagicMock()
        with (
            mock.patch.object(sys, "platform", platform),
            mock.patch.object(ctypes, "CDLL") as cdll,
            mock.patch.dict(sys.modules, {"rocm_sdk": rocm_sdk}),
        ):
            spdl.io.lib._preload_hip_runtime()

        cdll.assert_not_called()
        rocm_sdk.initialize_process.assert_not_called()


@unittest.skipUnless(
    sys.platform.startswith("linux"), "The HIP preload runs only on Linux."
)
class PreloadHipRuntimeTest(unittest.TestCase):
    def test_loads_the_runtime_of_rocm_packages(self) -> None:
        """Without a loaded HIP runtime, load the one of ROCm's packages."""
        rocm_sdk = mock.MagicMock()
        with (
            mock.patch.object(ctypes, "CDLL", side_effect=OSError()) as cdll,
            mock.patch.dict(sys.modules, {"rocm_sdk": rocm_sdk}),
        ):
            spdl.io.lib._preload_hip_runtime()

        cdll.assert_called_once_with(spdl.io.lib._HIP_RUNTIME, mode=os.RTLD_NOLOAD)
        rocm_sdk.initialize_process.assert_called_once_with(
            preload_shortnames=["amdhip64"]
        )

    def test_keeps_a_loaded_runtime(self) -> None:
        """Do not load a second HIP runtime, e.g. after PyTorch loaded one."""
        rocm_sdk = mock.MagicMock()
        with (
            mock.patch.object(ctypes, "CDLL") as cdll,
            mock.patch.dict(sys.modules, {"rocm_sdk": rocm_sdk}),
        ):
            spdl.io.lib._preload_hip_runtime()

        cdll.assert_called_once_with(spdl.io.lib._HIP_RUNTIME, mode=os.RTLD_NOLOAD)
        rocm_sdk.initialize_process.assert_not_called()

    def test_without_rocm_packages(self) -> None:
        """Leave the lookup to the dynamic linker without ROCm's packages."""
        with (
            mock.patch.object(ctypes, "CDLL", side_effect=OSError()),
            mock.patch.dict(sys.modules, {"rocm_sdk": None}),
            self.assertNoLogs(spdl.io.lib._LG, "WARNING"),
        ):
            spdl.io.lib._preload_hip_runtime()

    @parameterized.expand(
        [
            ("os_error", OSError("broken")),
            (
                "missing_core_package",
                ModuleNotFoundError(
                    "No module named '_rocm_sdk_core'", name="_rocm_sdk_core"
                ),
            ),
        ]
    )
    def test_preload_failure_still_imports_the_extension(
        self, _: str, error: Exception
    ) -> None:
        """A failure of ROCm's packages is a warning, and leaves HIP to the
        dynamic linker."""
        rocm_sdk = mock.MagicMock()
        rocm_sdk.initialize_process.side_effect = error
        ext = mock.MagicMock()
        modules = {"rocm_sdk": rocm_sdk, "spdl.io.lib._spdl_rocm": ext}
        with (
            mock.patch.object(ctypes, "CDLL", side_effect=OSError()),
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(spdl.io.lib, "_rocm_runtime_dirs", return_value=([], [])),
            self.assertLogs(spdl.io.lib._LG, "WARNING"),
        ):
            # The function without its cache, so the mock module is not kept.
            loaded = spdl.io.lib._import_libspdl_rocm.__wrapped__()  # type: ignore[attr-defined]

        self.assertIs(loaded, ext)
        ext.init.assert_called_once_with([], [])
