# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import inspect
import multiprocessing
import unittest
from types import ModuleType
from unittest import mock

import spdl.io
import spdl.io.lib
import spdl.io.utils
import torch

if not spdl.io.utils.built_with_nvjpeg():
    raise unittest.SkipTest("SPDL is not compiled with NVJPEG support")

DEFAULT_CUDA = 0


def _loaded_nvjpeg_libraries() -> list[str]:
    with open("/proc/self/maps") as f:
        return sorted({line.split()[-1] for line in f if "libnvjpeg" in line})


def _use_cuda_without_nvjpeg() -> list[str]:
    """Transfer data to the GPU, and return the nvJPEG libraries loaded."""
    buffer = spdl.io.transfer_buffer(
        torch.arange(16, dtype=torch.uint8),
        device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
    )
    assert spdl.io.to_torch(buffer).device.type == "cuda"
    return _loaded_nvjpeg_libraries()


class NvjpegExtensionTest(unittest.TestCase):
    def test_cuda_extension_does_not_load_nvjpeg(self) -> None:
        """The CUDA functions other than JPEG decoding do not load nvJPEG."""
        # A new process, so that nvJPEG is not loaded by other tests.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            loaded = pool.apply(_use_cuda_without_nvjpeg)

        self.assertEqual(loaded, [])

    def test_missing_nvjpeg_tells_how_to_install(self) -> None:
        """If the nvJPEG extension does not load, the error names the packages."""
        import_module = importlib.import_module

        def fail_nvjpeg(name: str) -> ModuleType:
            if name.endswith("._spdl_nvjpeg"):
                raise ImportError(
                    "libnvjpeg.so.13: cannot open shared object file: "
                    "No such file or directory"
                )
            return import_module(name)

        # The loader without the cache of the loaded module.
        load = inspect.unwrap(spdl.io.lib._import_libspdl_nvjpeg)
        with mock.patch.object(
            spdl.io.lib.importlib, "import_module", side_effect=fail_nvjpeg
        ):
            with self.assertRaisesRegex(RuntimeError, "nvidia-nvjpeg") as cm:
                load()

        self.assertIn("libnvjpeg.so.13", str(cm.exception))

    def test_build_without_nvjpeg_says_so(self) -> None:
        """Without nvJPEG support, the error does not tell to install nvJPEG."""
        import_module = importlib.import_module

        class _CoreWithoutNvjpeg:
            @staticmethod
            def built_with_nvjpeg() -> bool:
                return False

        def no_nvjpeg(name: str) -> object:
            if name.endswith("._spdl_core"):
                return _CoreWithoutNvjpeg
            return import_module(name)

        load = inspect.unwrap(spdl.io.lib._import_libspdl_nvjpeg)
        with mock.patch.object(
            spdl.io.lib.importlib, "import_module", side_effect=no_nvjpeg
        ):
            with self.assertRaisesRegex(RuntimeError, "not built with NVJPEG"):
                load()
