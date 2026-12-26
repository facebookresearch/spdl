# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Batch JPEG decoding with nvJPEG on one CUDA device."""

from __future__ import annotations

__all__ = [
    "CudaJpegDecoders",
    "cuda_jpeg_decoders",
]

import atexit
import threading
import weakref
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from spdl._internal import log_api_usage_once

from .lib import _libspdl_nvjpeg

if TYPE_CHECKING:
    from .lib._libspdl_cuda import CUDABuffer, CUDAConfig


_atexit_lock = threading.Lock()
_atexit_registered = False
_live: weakref.WeakSet[CudaJpegDecoders] = weakref.WeakSet()


def _shutdown_live() -> None:
    """Free the decoder states of the live objects before the interpreter
    finalizes, while the CUDA runtime is still loaded."""
    with _atexit_lock:
        live = list(_live)
    for decoders in live:
        decoders.shutdown()


def _register(decoders: CudaJpegDecoders) -> None:
    global _atexit_registered
    with _atexit_lock:
        _live.add(decoders)
        if not _atexit_registered:
            atexit.register(_shutdown_live)
            _atexit_registered = True


def _as_memoryview(data: bytes | bytearray | memoryview) -> memoryview:
    return data if isinstance(data, memoryview) else memoryview(data)


class CudaJpegDecoders:
    """CudaJpegDecoders()

    Decodes JPEG images with nvJPEG on one CUDA device, with the hardware JPEG
    decoders of the device (for example, on A100, H100 and GB300).

    .. note::

       On a GPU without hardware JPEG decoders (for example, T4 and consumer
       GPUs), the images are decoded with the CUDA implementation of nvJPEG.
       The decoding runs as CUDA kernels on the GPU, and nvJPEG chooses
       whether the first step (Huffman decoding) runs on the CPU or on the
       GPU. The images are decoded one at a time (with ``nvjpegDecode``),
       which is slower than the hardware JPEG decoders. The pool of decoder
       states and the stream rule work the same way.
       :py:attr:`has_hardware` and :py:attr:`backend` tell which decoder is
       used.

    Create one with :py:func:`cuda_jpeg_decoders`, and use one object per GPU,
    shared by threads. Any number of threads can call :py:meth:`decode` at the
    same time.

    The object keeps a pool of decoder states. A decoder state has the nvJPEG
    states and the buffers of one decoding call. Each call takes an idle state,
    or creates one if none is idle, and returns it at the end. Creating a state
    takes up to about 100 milliseconds, but the states are kept. So threads
    that come and go (for example, new threads for each epoch) do not pay this
    cost again.

    The output of each call is allocated with the allocator of the call's
    ``device_config``, and is ordered on its stream. See
    :ref:`cuda-jpeg-decoders-streams` for the use of the output on another
    stream.

    :py:func:`load_image_batch_nvjpeg` and :py:func:`decode_image_nvjpeg` use
    the decoders that SPDL shares for each device.

    .. seealso::

       :doc:`/notes/gpu_jpeg_decoding`: the design of this class, the stream
       rule, and benchmark results.

    .. versionadded:: 0.10.0
    """

    def __init__(self, native: Any, device_config: CUDAConfig) -> None:
        self._native = native
        self._device_config = device_config
        _register(self)

    def __enter__(self) -> CudaJpegDecoders:
        self._native.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

    def _config(self, device_config: CUDAConfig | None) -> CUDAConfig:
        return self._device_config if device_config is None else device_config

    def decode(
        self,
        data: Sequence[bytes | bytearray | memoryview],
        *,
        scale_width: int = -1,
        scale_height: int = -1,
        pix_fmt: str = "rgb",
        device_config: CUDAConfig | None = None,
        sync: bool = True,
    ) -> CUDABuffer:
        """Decode a batch of images into one buffer.

        The output is the same as :py:func:`load_image_batch_nvjpeg`.

        Args:
            data: The encoded images.
            scale_width, scale_height: Resize the images to this size. Give
                both or neither. Without them, all the images must have the
                same size.
            pix_fmt: The output pixel format: ``"rgb"``, ``"bgr"``,
                ``"rgb24"`` or ``"bgr24"``.
            device_config: The stream and the allocator of this call. If
                ``None``, the ``device_config`` of :py:func:`cuda_jpeg_decoders`
                is used.
            sync: Wait for the decoding before returning. If ``False``, the
                output is ordered on the stream of ``device_config``. Use the
                output on the same stream, or see
                :ref:`cuda-jpeg-decoders-streams`.

        Returns:
            A buffer of shape ``[N, C, H, W]`` (``[N, H, W, C]`` for
            ``"rgb24"`` and ``"bgr24"``).

        Raises:
            ValueError: If ``device_config`` names another device.
            RuntimeError: If an image cannot be decoded, or the decoders are
                shut down.
        """
        return self._native.decode(
            [_as_memoryview(d) for d in data],
            device_config=self._config(device_config),
            scale_width=scale_width,
            scale_height=scale_height,
            pix_fmt=pix_fmt,
            sync=sync,
        )

    def decode_image(
        self,
        data: bytes | bytearray | memoryview,
        *,
        scale_width: int = -1,
        scale_height: int = -1,
        pix_fmt: str = "rgb",
        device_config: CUDAConfig | None = None,
        sync: bool = True,
    ) -> CUDABuffer:
        """Decode one image.

        The output is the same as :py:func:`decode_image_nvjpeg` with one
        image. The arguments are the same as :py:meth:`decode`.

        Returns:
            A buffer of shape ``[C, H, W]`` (``[H, W, C]`` for ``"rgb24"`` and
            ``"bgr24"``).
        """
        return self._native.decode_image(
            _as_memoryview(data),
            device_config=self._config(device_config),
            scale_width=scale_width,
            scale_height=scale_height,
            pix_fmt=pix_fmt,
            sync=sync,
        )

    def shutdown(self, wait: bool = True) -> None:
        """Free the decoder states. Later calls raise ``RuntimeError``.

        Args:
            wait: Wait for the calls that run. If ``False``, their states are
                freed when they complete.
        """
        self._native.shutdown(wait)

    @property
    def device_index(self) -> int:
        """The CUDA device of the object."""
        return self._native.device_index

    @property
    def backend(self) -> str:
        """The backend: ``"hardware"``, ``"gpu_hybrid"`` or ``"single"``."""
        return self._native.backend

    @property
    def has_hardware(self) -> bool:
        """``True`` if the device has hardware JPEG decoders."""
        return self._native.has_hardware

    @property
    def max_batch_size(self) -> int:
        """The largest number of images in one batched nvJPEG call."""
        return self._native.max_batch_size

    @property
    def num_states(self) -> int:
        """The number of decoder states that the pool holds now."""
        return self._native.num_states

    @property
    def decode_buffer_bytes(self) -> int:
        """The total bytes of the decode buffers that the pool holds now."""
        return self._native.decode_buffer_bytes


def cuda_jpeg_decoders(
    device_config: CUDAConfig,
    *,
    max_batch_size: int = 64,
    backend: str | None = None,
    max_states: int | None = None,
    decode_buffer_bytes: int | None = None,
) -> CudaJpegDecoders:
    """**[Experimental]** Create a :py:class:`CudaJpegDecoders` for one GPU.

    The decoders use the hardware JPEG decoders of the GPU. On a GPU without
    them, the images are decoded with the CUDA implementation of nvJPEG
    (CUDA kernels on the GPU), one at a time, which is slower. See the note in
    :py:class:`CudaJpegDecoders`.
    :py:attr:`CudaJpegDecoders.has_hardware` and
    :py:attr:`CudaJpegDecoders.backend` tell which is used.

    Construction is cheap: nothing is created until the object is entered as
    a context manager or the first image is decoded.

    Example:

        .. code-block:: python

           cfg = spdl.io.cuda_config(
               device_index=0,
               allocator=(
                   torch.cuda.caching_allocator_alloc,
                   torch.cuda.caching_allocator_delete,
               ),
           )
           with spdl.io.cuda_jpeg_decoders(cfg) as decoders:
               buffer = decoders.decode(jpeg_bytes, scale_width=224, scale_height=224)
               images = spdl.io.to_torch(buffer)

    Args:
        device_config: The GPU, the stream and the allocator of the calls that
            do not give their own. See :py:func:`cuda_config`. A caching
            allocator gives better throughput: the default allocator waits
            for the device each time it frees memory.
        max_batch_size: The largest number of images in one batched nvJPEG
            call. Longer batches are decoded in chunks of this size.
        backend: ``"hardware"``, ``"gpu_hybrid"`` or ``"single"`` (one image at
            a time). If ``None``, ``"hardware"`` is used if the device has
            hardware JPEG decoders, and ``"single"`` if not.
        max_states: The maximum number of decoder states. At the maximum, a
            call waits for an idle state. ``None`` means no maximum: the pool
            grows to the number of concurrent calls.
        decode_buffer_bytes: The cap of the decode buffer of each state. The
            decode buffer holds the images that are resized. A call that needs
            more uses a temporary allocation from the allocator of its
            ``device_config``. ``None`` means no cap.

    Returns:
        The decoders.

    .. seealso::

       :doc:`/notes/gpu_jpeg_decoding`: the design of the decoders.

    With the hardware engines, the batched decode runs on a stream with the
    highest priority of the GPU, ordered with the stream of the call. On some
    GPUs (for example, A100), this keeps the decoding fast while other work
    fills the GPU. To decode on the stream of the call instead, set the
    environment variable ``SPDL_NVJPEG_HIGH_PRIORITY_STREAM=0`` before the
    first decode. It is read once for each process, at the first batched
    decode with the hardware engines. See
    :ref:`gpu-jpeg-decoding-priority-stream`.

    .. versionadded:: 0.10.0
    """
    log_api_usage_once("spdl.io.cuda_jpeg_decoders")
    native_class = getattr(_libspdl_nvjpeg, "_CudaJpegDecoders", None)
    if native_class is None:
        raise RuntimeError("SPDL is not built with NVJPEG support.")
    native = native_class(
        device_config,
        max_batch_size=max_batch_size,
        backend=backend,
        max_states=max_states,
        decode_buffer_bytes=decode_buffer_bytes,
    )
    return CudaJpegDecoders(native, device_config)
