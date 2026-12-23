# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import inspect
import os
import sys
import tempfile
import unittest
from unittest import mock

import spdl.io.lib


def _make_dirs(root: str, *paths: str) -> list[str]:
    dirs = [os.path.join(root, *p.split("/")) for p in paths]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs


class NvjpegDllDirsTest(unittest.TestCase):
    def test_pip_packages_and_cuda_toolkit(self) -> None:
        """The DLL directories of NVIDIA's pip packages and the CUDA Toolkit."""
        with (
            tempfile.TemporaryDirectory() as site,
            tempfile.TemporaryDirectory() as cuda,
        ):
            expected = _make_dirs(
                site, "nvidia/cu13/bin/x86_64", "nvidia/nvjpeg/bin"
            ) + _make_dirs(cuda, "bin/x64", "bin")

            dirs = spdl.io.lib._nvjpeg_dll_dirs([site], {"CUDA_PATH": cuda})

        self.assertEqual(dirs, expected)

    def test_missing_dirs_are_skipped(self) -> None:
        """Only the directories that exist are returned."""
        with (
            tempfile.TemporaryDirectory() as site,
            tempfile.TemporaryDirectory() as cuda,
        ):
            expected = _make_dirs(site, "nvidia/cu13/bin/x86_64")
            # The library directory of the pip package has no DLL.
            _make_dirs(site, "nvidia/cu13/lib")

            dirs = spdl.io.lib._nvjpeg_dll_dirs([site], {"CUDA_PATH": cuda})

        self.assertEqual(dirs, expected)

    def test_override_is_the_only_dir(self) -> None:
        """`SPDL_NVJPEG_DLL_DIR` replaces the other directories."""
        with (
            tempfile.TemporaryDirectory() as site,
            tempfile.TemporaryDirectory() as dll_dir,
        ):
            _make_dirs(site, "nvidia/cu13/bin/x86_64")

            dirs = spdl.io.lib._nvjpeg_dll_dirs(
                [site], {"SPDL_NVJPEG_DLL_DIR": dll_dir, "CUDA_PATH": site}
            )

        self.assertEqual(dirs, [dll_dir])

    def test_dirs_are_added_once_on_windows(self) -> None:
        """On Windows, each directory is added once, and its handle is kept."""
        with tempfile.TemporaryDirectory() as site:
            expected = _make_dirs(site, "nvidia/cu13/bin/x86_64")
            with (
                mock.patch.object(spdl.io.lib, "sys", mock.Mock(platform="win32")),
                mock.patch.object(
                    spdl.io.lib, "_site_packages_dirs", return_value=[site]
                ),
                mock.patch.dict(spdl.io.lib.os.environ, clear=True),
                mock.patch.dict(spdl.io.lib._NVJPEG_DLL_DIRECTORIES, clear=True),
                mock.patch.object(
                    spdl.io.lib.os, "add_dll_directory", create=True
                ) as add_dll_directory,
            ):
                spdl.io.lib._add_nvjpeg_dll_directories()
                spdl.io.lib._add_nvjpeg_dll_directories()
                added = dict(spdl.io.lib._NVJPEG_DLL_DIRECTORIES)

        add_dll_directory.assert_called_once_with(expected[0])
        self.assertEqual(added, {expected[0]: add_dll_directory.return_value})

    def test_relative_override_is_added_as_absolute_path(self) -> None:
        """A relative `SPDL_NVJPEG_DLL_DIR` is added as an absolute path,
        which `os.add_dll_directory` needs."""
        with tempfile.TemporaryDirectory() as work_dir:
            _make_dirs(work_dir, "dlls")
            cwd = os.getcwd()
            os.chdir(work_dir)
            try:
                with (
                    mock.patch.object(spdl.io.lib, "sys", mock.Mock(platform="win32")),
                    mock.patch.dict(
                        spdl.io.lib.os.environ, {"SPDL_NVJPEG_DLL_DIR": "dlls"}
                    ),
                    mock.patch.dict(spdl.io.lib._NVJPEG_DLL_DIRECTORIES, clear=True),
                    mock.patch.object(
                        spdl.io.lib.os, "add_dll_directory", create=True
                    ) as add_dll_directory,
                ):
                    spdl.io.lib._add_nvjpeg_dll_directories()
                    expected = os.path.join(os.getcwd(), "dlls")
            finally:
                os.chdir(cwd)

        add_dll_directory.assert_called_once_with(expected)
        self.assertTrue(os.path.isabs(add_dll_directory.call_args.args[0]))

    def test_dir_that_cannot_be_added_is_skipped(self) -> None:
        """If `os.add_dll_directory` fails for a directory, the error does not
        escape, and the other directories are added."""
        with tempfile.TemporaryDirectory() as site:
            failing, working = _make_dirs(
                site, "nvidia/cu13/bin/x86_64", "nvidia/nvjpeg/bin"
            )

            def add(path: str) -> object:
                if path == failing:
                    raise OSError(87, "The parameter is incorrect")
                return mock.sentinel.handle

            with (
                mock.patch.object(spdl.io.lib, "sys", mock.Mock(platform="win32")),
                mock.patch.object(
                    spdl.io.lib, "_site_packages_dirs", return_value=[site]
                ),
                mock.patch.dict(spdl.io.lib.os.environ, clear=True),
                mock.patch.dict(spdl.io.lib._NVJPEG_DLL_DIRECTORIES, clear=True),
                mock.patch.object(
                    spdl.io.lib.os, "add_dll_directory", create=True, side_effect=add
                ),
            ):
                spdl.io.lib._add_nvjpeg_dll_directories()
                added = dict(spdl.io.lib._NVJPEG_DLL_DIRECTORIES)

        self.assertEqual(added, {working: mock.sentinel.handle})

    def test_dirs_are_not_added_on_other_platforms(self) -> None:
        """The DLL search path is changed only on Windows."""
        with (
            mock.patch.object(spdl.io.lib, "sys", mock.Mock(platform="linux")),
            mock.patch.object(spdl.io.lib, "_nvjpeg_dll_dirs") as dll_dirs,
        ):
            spdl.io.lib._add_nvjpeg_dll_directories()

        dll_dirs.assert_not_called()

    def test_missing_dll_message_on_windows(self) -> None:
        """On Windows, the error also tells where SPDL looks for the DLL."""
        import_module = importlib.import_module

        class _CoreWithNvjpeg:
            @staticmethod
            def built_with_nvjpeg() -> bool:
                return True

        def fail_nvjpeg(name: str) -> object:
            if name.endswith("._spdl_core"):
                return _CoreWithNvjpeg
            if name.endswith("._spdl_nvjpeg"):
                raise ImportError("DLL load failed while importing _spdl_nvjpeg")
            return import_module(name)

        # The loader without the cache of the loaded module.
        load = inspect.unwrap(spdl.io.lib._import_libspdl_nvjpeg)
        with (
            mock.patch.object(spdl.io.lib, "sys", mock.Mock(platform="win32")),
            mock.patch.object(spdl.io.lib, "_add_nvjpeg_dll_directories"),
            mock.patch.object(spdl.io.lib, "_import_libspdl_cuda"),
            mock.patch.object(
                spdl.io.lib.importlib, "import_module", side_effect=fail_nvjpeg
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "nvidia-nvjpeg") as cm:
                load()

        self.assertIn("SPDL_NVJPEG_DLL_DIR", str(cm.exception))
        self.assertIn(r"%CUDA_PATH%\bin\x64", str(cm.exception))

    @unittest.skipUnless(
        sys.platform == "win32" and importlib.util.find_spec("nvidia") is not None,
        "This test needs NVIDIA's pip packages on Windows.",
    )
    def test_installed_pip_package_is_found(self) -> None:
        """The installed nvJPEG pip package (`nvidia-nvjpeg`) is found."""
        dirs = spdl.io.lib._nvjpeg_dll_dirs(
            spdl.io.lib._site_packages_dirs(), os.environ
        )

        dlls = [f for d in dirs for f in os.listdir(d) if f.startswith("nvjpeg64_")]
        self.assertNotEqual(dlls, [], f"No nvJPEG DLL in {dirs}")
