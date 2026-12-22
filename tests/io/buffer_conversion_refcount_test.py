# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import ctypes
import gc
import sys
import unittest

import numpy as np
import spdl.io
import spdl.io.utils
from spdl.io import get_video_filter_desc

from ..fixture import FFMPEG_CLI, get_sample


class TestBufferConversionRefcount(unittest.TestCase):
    def test_buffer_conversion_refcount(self) -> None:
        """NumPy array created from Buffer should increment a reference to the buffer
        so that array keeps working after the original Buffer variable is deleted.
        """
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
            "-frames:v 100 sample.mp4"
        )
        sample = get_sample(cmd)

        buf = spdl.io.load_video(
            sample.path,
            filter_desc=get_video_filter_desc(pix_fmt="rgb24"),
        )

        self.assertTrue(hasattr(buf, "__array_interface__"))
        print(f"{buf.__array_interface__=}")

        gc.collect()

        n = sys.getrefcount(buf)

        arr = np.array(buf, copy=False)

        n1 = sys.getrefcount(buf)
        self.assertEqual(n1, n + 1)

        print(f"{arr.__array_interface__=}")
        self.assertIsNot(arr.__array_interface__, buf.__array_interface__)
        self.assertEqual(arr.__array_interface__, buf.__array_interface__)

        vals = arr.tolist()

        # Not sure if this will properly fail in case that NumPy array does not
        # keep the reference to the Buffer object. But let's do it anyways
        del buf
        gc.collect()

        vals2 = arr.tolist()
        self.assertEqual(vals, vals2)


class TestBufferProtocol(unittest.TestCase):
    def test_buffer_protocol_matches_array_interface(self) -> None:
        """The buffer export and the array interface expose the same array."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=duration=1 "
            "-ac 2 -c:a pcm_s16le sample.wav"
        )
        sample = get_sample(cmd)
        buf = spdl.io.load_audio(sample.path, filter_desc=None)

        view = memoryview(buf)  # type: ignore[arg-type]
        interface = buf.__array_interface__

        self.assertEqual(view.shape, interface["shape"])
        self.assertEqual(np.dtype(view.format), np.dtype(interface["typestr"]))
        self.assertFalse(view.readonly)
        np.testing.assert_array_equal(
            np.asarray(view), np.asarray(_ArrayInterfaceOnly(interface))
        )

    def test_buffer_request_flags(self) -> None:
        """The buffer export follows the contiguity requests."""
        buffers = {}
        for channels in (1, 2):
            cmd = (
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=duration=1 "
                f"-ac {channels} -c:a pcm_s16le sample.wav"
            )
            sample = get_sample(cmd)
            buffers[channels] = spdl.io.load_audio(sample.path, filter_desc=None)

        cases = [
            (2, _PyBUF_F_CONTIGUOUS, False),
            (2, _PyBUF_C_CONTIGUOUS, True),
            (2, _PyBUF_ANY_CONTIGUOUS, True),
            (2, _PyBUF_WRITABLE, True),
            (2, _PyBUF_FORMAT, False),
            (1, _PyBUF_F_CONTIGUOUS, True),
        ]
        for channels, flags, exportable in cases:
            with self.subTest(channels=channels, flags=flags):
                if exportable:
                    _export_buffer(buffers[channels], flags)
                else:
                    with self.assertRaises(BufferError):
                        _export_buffer(buffers[channels], flags)


class _ArrayInterfaceOnly:
    """Expose only the array interface, so NumPy does not use the buffer."""

    def __init__(self, interface: dict[str, object]) -> None:
        self.__array_interface__ = interface


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_PyBUF_WRITABLE = 0x0001
_PyBUF_FORMAT = 0x0004
_PyBUF_STRIDES = 0x0010 | 0x0008
_PyBUF_C_CONTIGUOUS = 0x0020 | _PyBUF_STRIDES
_PyBUF_F_CONTIGUOUS = 0x0040 | _PyBUF_STRIDES
_PyBUF_ANY_CONTIGUOUS = 0x0080 | _PyBUF_STRIDES


def _export_buffer(obj: object, flags: int) -> None:
    """Export the buffer of ``obj`` with ``flags`` and release it.

    Raises the error of the export, e.g. ``BufferError``.
    """
    pointer = ctypes.POINTER(_PyBuffer)
    get = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, pointer, ctypes.c_int)(
        ("PyObject_GetBuffer", ctypes.pythonapi)
    )
    release = ctypes.PYFUNCTYPE(None, pointer)(("PyBuffer_Release", ctypes.pythonapi))
    view = _PyBuffer()
    get(obj, ctypes.byref(view), flags)
    release(ctypes.byref(view))
