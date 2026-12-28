# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from types import ModuleType
from typing import Any, cast, Protocol, runtime_checkable, TYPE_CHECKING

from . import _fuse
from ._internal import import_utils

torch: ModuleType = import_utils.lazy_import("torch")
cuda: ModuleType = import_utils.lazy_import("numba.cuda")
jax: ModuleType = import_utils.lazy_import("jax")
np: ModuleType = import_utils.lazy_import("numpy")

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

    from .lib import _libspdl_cuda

    CUDABuffer = _libspdl_cuda.CUDABuffer


# `numpy.ndarray`, after the first call of `to_numpy`.
_ndarray: type | None = None

__all__ = [
    "to_numba",
    "to_numpy",
    "to_torch",
    "to_jax",
    "ArrayInterface",
    "CUDAArrayInterface",
]


@runtime_checkable
class ArrayInterface(Protocol):
    """ArrayInterface()

    Protocol for objects that implement the NumPy Array Interface Protocol.

    Objects implementing this protocol expose their data through the
    ``__array_interface__`` attribute, allowing zero-copy conversion to NumPy arrays.

    See: https://numpy.org/doc/stable/reference/arrays.interface.html
    """

    @property
    def __array_interface__(self) -> dict[str, Any]:
        """Return a dictionary containing array interface metadata.

        The dictionary must contain:
            - ``version``: Protocol version (3)
            - ``shape``: Tuple of array dimensions
            - ``typestr``: Data type string
            - ``data``: Tuple of (data_pointer, read_only_flag)
            - ``owner``: Optional object owning the data buffer

        Returns:
            Dictionary with array interface metadata.
        """
        ...


@runtime_checkable
class CUDAArrayInterface(Protocol):
    """CUDAArrayInterface()

    Protocol for objects that implement the CUDA Array Interface Protocol.

    Objects implementing this protocol expose their CUDA data through the
    ``__cuda_array_interface__`` attribute, allowing zero-copy conversion to
    CUDA-aware libraries like PyTorch and Numba.

    See: https://numba.pydata.org/numba-doc/latest/cuda/cuda_array_interface.html
    """

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        """Return a dictionary containing CUDA array interface metadata.

        The dictionary must contain:
            - ``version``: Protocol version (typically 3)
            - ``shape``: Tuple of array dimensions
            - ``typestr``: Data type string
            - ``data``: Tuple of (data_pointer, read_only_flag)
            - ``strides``: Optional tuple of strides (in bytes)
            - ``descr``: Optional data type descriptor
            - ``mask``: Optional mask array interface

        Returns:
            Dictionary with CUDA array interface metadata.
        """
        ...


def to_numpy(buffer: ArrayInterface) -> "NDArray":
    """Convert to NumPy NDArray.

    Args:
        buffer: Object that implements the array interface protocol
        (has ``__array_interface__``).

    Returns:
        (NDArray): A NumPy array.

    See also:
        https://numpy.org/doc/stable/reference/arrays.interface.html
    """
    global _ndarray
    # A NumPy array, for example the output of `downscale_area`, is returned
    # as it is.
    if type(buffer) is _ndarray:
        return cast("NDArray", buffer)
    if isinstance(buffer, _fuse._Symbol):
        buffer = _fuse._unwrap_materialized(buffer)
        if _fuse._is_symbol(buffer):
            return _fuse._record_post(buffer, to_numpy)
    # Look up the type first. Reading the attribute of the object can make the
    # interface dictionary, which NumPy makes again.
    if not (
        hasattr(type(buffer), "__array_interface__")
        or hasattr(buffer, "__array_interface__")
    ):
        raise RuntimeError(
            "The given object does not have `__array_interface__` attribute."
        )
    # `np` is imported only when needed, so the type is kept at the first call.
    _ndarray = np.ndarray
    return np.array(buffer, copy=False)


def to_torch(buffer: "ArrayInterface | CUDABuffer") -> "Tensor":
    """Convert to PyTorch Tensor.

    Args:
        buffer: Object that implements the array interface protocol
        (has ``__array_interface__``) or :py:class:`CUDABuffer` object.

    Returns:
        (torch.Tensor): A PyTorch Tensor.
    """
    if isinstance(buffer, _fuse._Symbol):
        buffer = _fuse._unwrap_materialized(buffer)
        if _fuse._is_symbol(buffer):
            return _fuse._record_post(buffer, to_torch)
    if (interface := getattr(buffer, "__cuda_array_interface__", None)) is not None:
        # Note: this is to silence pyre errors.
        # Usually, it should be asserting that `buffer` is a CUDABuffer,
        # but CUDABuffer class is a stub, so it would fail.
        assert not isinstance(buffer, ArrayInterface)
        if any(s == 0 for s in interface.get("shape", [])):
            raise ValueError("0-element array is not supported.")

        data_ptr = interface["data"][0]
        tensor = torch.as_tensor(buffer, device=f"cuda:{buffer.device_index}")
        if tensor.data_ptr() == 0:
            raise RuntimeError(
                "Failed to convert to PyTorch Tensor. "
                f"src: {data_ptr}, dst: {tensor.data_ptr()}, device: {buffer.device_index}"
            )
        if tensor.data_ptr() != data_ptr:
            raise RuntimeError(
                "[INTERNAL ERROR] Failed to perform zero-copy conversion to PyTorch Tensor. "
                f"src: {data_ptr}, dst: {tensor.data_ptr()}, device: {buffer.device_index}"
            )
        return tensor

    # NumPy reads `__array_interface__`. `from_numpy` shares the memory, as
    # `as_tensor` does, and it does not release the GIL.
    return torch.from_numpy(np.array(buffer, copy=False))


def to_numba(buffer: ArrayInterface | CUDAArrayInterface) -> object:
    """Convert to Numba DeviceNDArray or NumPy NDArray.

    Args:
        buffer: Object that implements the array interface protocol
        (has ``__array_interface__``) or
        CUDA array interface protocol (has ``__cuda_array_interface__``).

    Returns:
        (DeviceNDArray or NDArray): A Numba DeviceNDArray or NumPy NDArray.

    See Also:
        https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html
    """
    buffer = _fuse._unwrap_materialized(buffer)
    if _fuse._is_symbol(buffer):
        return _fuse._record_post(buffer, to_numba)
    if hasattr(buffer, "__cuda_array_interface__"):
        return cuda.as_cuda_array(buffer)

    return np.array(buffer, copy=False)


def to_jax(buffer: ArrayInterface) -> object:
    """Convert to JAX Array.

    Args:
        buffer: Object that implements the array interface protocol
        (has ``__array_interface__``).

    Returns:
        (jax.Array): A JAX Array.
    """
    buffer = _fuse._unwrap_materialized(buffer)
    if _fuse._is_symbol(buffer):
        return _fuse._record_post(buffer, to_jax)
    return jax.numpy.array(buffer, copy=False)
