# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import os
from collections.abc import Iterable
from typing import Any

from .lib import _libspdl

__all__ = [
    "_as_storage",
    "_check_no_overlap",
    "_resolve_src",
]


def _resolve_src(obj: object) -> str | memoryview:
    if hasattr(obj, "numpy"):  # torch tensor
        obj = obj.numpy()  # pyre-ignore: [16]

    match obj:
        case str():
            # pyrefly: ignore [bad-return]
            return obj
        case memoryview():
            # Keep an independent export alive. Returning the caller's memoryview directly
            # would let them release it while native code still holds the borrowed pointer,
            # after which a mutable exporter could be resized and invalidate that pointer.
            return memoryview(obj)
        case _ if hasattr(obj, "__fspath__"):
            # pyrefly: ignore [no-matching-overload]
            return os.fspath(obj)
        case _:
            try:
                return memoryview(obj)  # type: ignore[arg-type]
            except TypeError as e:
                raise TypeError(
                    "The source must be either path-like object or buffer-like object. "
                    f"Found: {type(obj)=}, {dir(obj)=}"
                ) from e


def _as_storage(storage: Any) -> Any:
    """The ``CPUStorage`` of a ``storage`` argument.

    A ``memoryview`` becomes a storage on its memory. The storage does not own
    the memory, and keeps the ``memoryview`` exported while it exists, so the
    memory stays valid while a buffer on it exists."""
    if storage is None:
        return None
    if not isinstance(storage, memoryview):
        if not isinstance(storage, _libspdl.CPUStorage):
            raise TypeError(
                "`storage` must be a `CPUStorage` or a `memoryview`. "
                f"Found: {type(storage).__name__}. "
                "To write into the memory of an array, pass `memoryview(array)`."
            )
        return storage
    try:
        readonly = storage.readonly
    except ValueError:
        raise ValueError("`storage` is a released `memoryview`.") from None
    if readonly:
        raise ValueError("`storage` is a read-only `memoryview`.")
    if not storage.c_contiguous:
        raise ValueError(
            "`storage` must be a C-contiguous `memoryview`. "
            f"Found: shape={storage.shape}, strides={storage.strides}."
        )
    return _libspdl._memoryview_storage(storage)


def _check_no_overlap(srcs: Iterable[object], storage: object) -> None:
    """Raise ``ValueError`` if the memory of ``storage`` (a ``memoryview``)
    overlaps the memory of a source."""
    if not isinstance(storage, memoryview):
        return
    dst = _libspdl._buffer_range(storage)
    if dst is None:
        return
    for src in srcs:
        if isinstance(src, (str, bytes)) or (r := _libspdl._buffer_range(src)) is None:
            continue
        if r[0] < dst[0] + dst[1] and dst[0] < r[0] + r[1]:
            raise ValueError(
                "The memory of `storage` overlaps the memory of a source: "
                f"storage [{dst[0]:#x}, {dst[0] + dst[1]:#x}), "
                f"source [{r[0]:#x}, {r[0] + r[1]:#x})."
            )
