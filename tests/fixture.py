# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import DTypeLike, NDArray

FFMPEG_CLI: str = "ffmpeg"

try:
    from .fb import FFMPEG_CLI as _FB_FFMPEG_CLI
except ImportError:
    pass
else:
    FFMPEG_CLI = _FB_FFMPEG_CLI


__all__ = [
    "get_sample",
    "get_samples",
    "SrcInfo",
    "load_ref_video",
    "load_ref_image",
    "jpeg_bilinear_rgb",
    "FFMPEG_CLI",
]


# The largest difference between SPDL's YUV to RGB kernel and the filter
# graph (swscale), for 8-bit and for 10-bit frames.
RGB_ATOL_8BIT = 3
RGB_ATOL_10BIT = 13


def bt601_nearest_chroma_rgb(
    planes: list[NDArray[np.uint8]],
    log2_chroma_w: int,
    log2_chroma_h: int,
    full_range: bool,
) -> NDArray[np.uint8]:
    """The BT.601 conversion of 8-bit Y, U and V planes (each ``(height,
    width)``) to RGB24 in floating point, rounded half up. Pixel ``(x, y)``
    takes the chroma sample ``(x >> log2_chroma_w, y >> log2_chroma_h)``, so
    with an odd width or height, the last column or row takes the last chroma
    sample. SPDL's YUV to RGB kernel is within 1 of it."""
    kr, kb = 0.299, 0.114
    kg = 1 - kr - kb
    y_scale, c_scale, y_offset = (
        (1.0, 1.0, 0.0) if full_range else (255 / 219, 255 / 224, 16.0)
    )
    matrix = np.array(
        [
            [1, 0, 2 * (1 - kr)],
            [1, -2 * (1 - kb) * kb / kg, -2 * (1 - kr) * kr / kg],
            [1, 2 * (1 - kb), 0],
        ]
    ) * np.array([y_scale, c_scale, c_scale])
    y = planes[0].astype(np.float64) - y_offset
    h, w = y.shape

    def spread(c: NDArray[np.uint8]) -> NDArray[np.float64]:
        c = c.repeat(1 << log2_chroma_h, axis=0).repeat(1 << log2_chroma_w, axis=1)
        return c[:h, :w].astype(np.float64) - 128

    yuv = np.stack([y, spread(planes[1]), spread(planes[2])], axis=-1)
    rgb = np.floor(yuv @ matrix.T + 0.5)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def jpeg_bilinear_rgb(
    planes: list[NDArray[np.uint8]],
    log2_chroma_h: int,
) -> NDArray[np.uint8]:
    """The RGB24 of the reference JPEG decoder from 8-bit Y, U and V planes
    (4:2:0 with ``log2_chroma_h=1``, 4:2:2 with ``0``), written from its
    definition. The chroma is upsampled with its triangle filter and its
    rounding: in a row, the samples ``2k`` and ``2k + 1`` are
    ``(3 * c[k] + c[k - 1] + 1) >> 2`` and ``(3 * c[k] + c[k + 1] + 2) >> 2``;
    with 4:2:0, the rows are first summed as ``3 * near + far``, and the columns
    give ``(... + 8) >> 4`` and ``(... + 7) >> 4``. The samples beyond the edges
    repeat the edge samples, and chroma planes at most 2 samples wide are
    replicated. Then the samples are converted with its fixed-point BT.601
    tables (16 fractional bits). SPDL's default conversion of JPEG images gives
    exactly this."""
    y = planes[0].astype(np.int64)
    h, w = y.shape

    def upsample(c: NDArray[np.uint8]) -> NDArray[np.int64]:
        c = c.astype(np.int64)
        if c.shape[1] <= 2:
            return c.repeat(1 << log2_chroma_h, axis=0).repeat(2, axis=1)[:h, :w]
        rows, shift, bias = c, 2, (1, 2)
        if log2_chroma_h:
            above = np.vstack([c[:1], c[:-1]])
            below = np.vstack([c[1:], c[-1:]])
            rows = np.empty((2 * c.shape[0], c.shape[1]), dtype=np.int64)
            rows[0::2] = 3 * c + above
            rows[1::2] = 3 * c + below
            shift, bias = 4, (8, 7)
        left = np.hstack([rows[:, :1], rows[:, :-1]])
        right = np.hstack([rows[:, 1:], rows[:, -1:]])
        out = np.empty((rows.shape[0], 2 * rows.shape[1]), dtype=np.int64)
        out[:, 0::2] = (3 * rows + left + bias[0]) >> shift
        out[:, 1::2] = (3 * rows + right + bias[1]) >> shift
        return out[:h, :w]

    def fix(v: float) -> int:
        return int(v * (1 << 16) + 0.5)

    cb = upsample(planes[1]) - 128
    cr = upsample(planes[2]) - 128
    half = 1 << 15
    r = y + ((fix(1.40200) * cr + half) >> 16)
    g = y + ((-fix(0.34414) * cb - fix(0.71414) * cr + half) >> 16)
    b = y + ((fix(1.77200) * cb + half) >> 16)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def assert_rgb_close(hyp: NDArray, ref: NDArray, atol: int = RGB_ATOL_8BIT) -> None:
    """Assert that two RGB arrays are the same within ``atol`` per value.

    Decoding to RGB24 into a buffer converts YUV to RGB with SPDL's kernel,
    which differs from the filter graph's (swscale) by up to 3 for 8-bit
    frames, and by up to 13 for 10-bit frames (pass ``RGB_ATOL_10BIT``).
    """
    np.testing.assert_equal(hyp.shape, ref.shape)
    np.testing.assert_equal(hyp.dtype, ref.dtype)
    np.testing.assert_allclose(
        hyp.astype(np.int32), ref.astype(np.int32), rtol=0, atol=atol
    )


def _run_in_tmpdir(cmd: str, tmp_dir: Path) -> None:
    print(f"\n{'-' * 40}", flush=True, file=sys.stderr)
    print(f"- Executing `{cmd}`", flush=True, file=sys.stderr)
    print(f"{'-' * 40}\n", flush=True, file=sys.stderr)
    subprocess.run(cmd, cwd=tmp_dir, shell=True, check=True, capture_output=False)


@dataclass
class SrcInfo:
    path: str
    _tmp_dir: TemporaryDirectory[str]


def get_sample(cmd: str) -> SrcInfo:
    samples = get_samples(cmd)
    assert len(samples) == 1, f"There must be one sample. Found: {len(samples)}"
    return samples[0]


def get_samples(cmd: str) -> list[SrcInfo]:
    # ``ignore_cleanup_errors`` keeps Windows from raising
    # ``PermissionError`` at GC time when ffmpeg/test handles linger past
    # the ``with`` block (the file is unlinked best-effort).
    tmp_dir = TemporaryDirectory(ignore_cleanup_errors=True)
    tmp_path = Path(tmp_dir.name)

    _run_in_tmpdir(cmd.strip(), tmp_path)
    return [SrcInfo(str(f), tmp_dir) for f in tmp_path.glob("**/*") if f.is_file()]


def load_ref_data(
    cmd: list[str],
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike = np.uint8,  # pyre-fixme[24]
) -> NDArray[np.uint8]:
    print(f"\n{'-' * 40}", flush=True, file=sys.stderr)
    print(f"- Executing `{' '.join(cmd)}`", flush=True, file=sys.stderr)
    print(f"{'-' * 40}\n", flush=True, file=sys.stderr)
    process = subprocess.run(cmd, stdout=subprocess.PIPE, bufsize=10**8, check=True)
    return np.frombuffer(process.stdout, dtype).reshape(*shape)


def load_ref_audio(
    path: str,
    shape: tuple[int, ...],
    *,
    filter_desc: str | None = "aformat=sample_fmts=fltp",
    format: str = "f32le",
    dtype: DTypeLike = np.float32,  # pyre-fixme[24]
) -> NDArray[np.uint8]:
    # fmt: off
    cmd = [
        FFMPEG_CLI,
        "-hide_banner",
        "-loglevel", "debug",
        "-y",
        "-i", path,
        "-v", "verbose",
    ]
    if filter_desc:
        cmd.extend(["-af", filter_desc])
    # fmt: on
    cmd.extend(["-f", format, "pipe:"])
    return load_ref_data(cmd, shape, dtype=dtype)


def _get_video_ref_cmd(
    path: str,
    filter_desc: str | None,
    filter_complex: str | None = None,
    raw: dict[str, str] | None = None,
) -> list[str]:
    # fmt: off
    command = [
        FFMPEG_CLI,
        "-hide_banner",
        "-loglevel", "debug",
        "-v", "verbose",
        "-y",
    ]
    # fmt: on
    if raw is not None:
        command.extend(
            [
                "-f",
                "rawvideo",
                "-pixel_format",
                raw["pix_fmt"],
                "-video_size",
                f"{raw['width']}x{raw['height']}",
            ]
        )

    command.extend(["-i", path])

    if filter_desc is not None:
        command.extend(["-vf", filter_desc])
    if filter_complex is not None:
        command.extend(["-filter_complex", filter_complex])
    command.extend(["-f", "rawvideo", "pipe:"])
    return command


def load_ref_video(
    path: str,
    shape: tuple[int, ...],
    *,
    filter_desc: str | None = "format=pix_fmts=rgb24",
    filter_complex: str | None = None,
    dtype: DTypeLike = np.uint8,  # pyre-fixme[24]
    raw: dict[str, str] | None = None,
) -> NDArray[np.uint8]:
    cmd = _get_video_ref_cmd(path, filter_desc, filter_complex, raw)
    return load_ref_data(cmd, shape, dtype=dtype)


def load_ref_image(
    path: str,
    shape: tuple[int, ...],
    *,
    filter_desc: str | None = "format=pix_fmts=rgb24",
    dtype: DTypeLike = np.uint8,  # pyre-fixme[24]
) -> NDArray[np.uint8]:
    return load_ref_video(path, shape, dtype=dtype, filter_desc=filter_desc)
