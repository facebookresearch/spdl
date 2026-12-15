# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import _sampling
from .lib import _libspdl

if TYPE_CHECKING:
    from ._sampling import IndexLike, SamplingConfig
    from .lib._spdl_core import VideoPackets

__all__ = [
    "_resolve_src",
    "_select_frames",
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


def _select_frames(
    packets: "VideoPackets",
    sampling_config: "SamplingConfig | IndexLike | None",
    timestamps: Sequence[float] | None,
) -> Sequence[int]:
    """The frame indices selected by ``sampling_config`` or by ``timestamps``
    (the frames displayed at the given times): exactly one of them. Shared by
    the CPU and GPU sample decoding functions."""
    if timestamps is not None:
        if sampling_config is not None:
            raise ValueError(
                "`sampling_config` and `timestamps` are mutually exclusive."
            )
        if len(timestamps) == 0:
            raise ValueError("`timestamps` must not be empty.")
        return _libspdl._frame_indices_at(packets, list(timestamps))  # type: ignore[attr-defined]
    if sampling_config is None:
        raise ValueError("Give `sampling_config` or `timestamps`.")
    return _sampling._resolve_sampling(packets, _sampling._as_config(sampling_config))
