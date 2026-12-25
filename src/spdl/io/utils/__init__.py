# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Utility functions."""

from ._build import (
    built_with_cuda,
    built_with_nvcodec,
    built_with_nvjpeg,
    built_with_rocm,
)
from ._ffmpeg import (
    get_ffmpeg_filters,
    get_ffmpeg_log_level,
    get_ffmpeg_versions,
    set_ffmpeg_log_level,
)
from ._gpu import (
    get_nvdec_caps,
    get_nvjpeg_caps,
    get_rocm_decoder_caps,
    NvJpegCaps,
    VideoDecoderCaps,
)
from ._tracing import (
    trace_counter,
    trace_event,
    trace_gc,
    tracing,
)

__all__ = [
    "built_with_cuda",
    "built_with_nvcodec",
    "built_with_nvjpeg",
    "built_with_rocm",
    "get_ffmpeg_filters",
    "get_ffmpeg_log_level",
    "get_ffmpeg_versions",
    "get_nvdec_caps",
    "get_nvjpeg_caps",
    "get_rocm_decoder_caps",
    "NvJpegCaps",
    "set_ffmpeg_log_level",
    "trace_counter",
    "trace_event",
    "trace_gc",
    "tracing",
    "VideoDecoderCaps",
]
