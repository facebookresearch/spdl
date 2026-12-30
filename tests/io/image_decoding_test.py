# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import operator
import unittest
from typing import Any

import numpy as np
import spdl.io
import spdl.io.utils
from numpy.typing import NDArray
from parameterized import parameterized
from spdl.io import get_video_filter_desc
from spdl.io.utils import get_ffmpeg_versions

from ..fixture import (
    assert_rgb_close,
    bt601_nearest_chroma_rgb,
    FFMPEG_CLI,
    get_sample,
    get_samples,
    jpeg_bilinear_rgb,
    load_ref_data,
    load_ref_image,
)

# The chroma upsampling of the filter graph's swscale, which the reference
# images of the FFmpeg CLI take, and of the versions before 0.10.0.
_NEAREST = spdl.io.decode_config(chroma_upsampling="nearest")


def _load_image(src, filter_desc="format=pix_fmts=rgb24", decode_config=None):
    return spdl.io.to_numpy(
        spdl.io.load_image(src, filter_desc=filter_desc, decode_config=decode_config)
    )


def _rows_of_width(planes: NDArray[np.uint8], width: int) -> NDArray[np.uint8]:
    """The planes in one channel of rows of ``width``. Zeros fill the last row."""
    rows = -(-planes.size // width)
    return np.pad(planes, (0, rows * width - planes.size)).reshape(1, rows, width)


def _assert_all_ge(x, val) -> None:
    np.testing.assert_array_compare(
        operator.ge, x, val, header=f"Arrays are not all >= {val}"
    )


def _assert_all_le(x, val) -> None:
    np.testing.assert_array_compare(
        operator.le, x, val, header=f"Arrays are not all <= {val}"
    )


class TestDecodeImage(unittest.TestCase):
    def test_decode_image_gray16_native(self) -> None:
        """Can decode gray16 PNG image (16be) as-is"""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y                                 \
            -f lavfi -i color=0xFFFFFF:size=32x32,format=gray16be \
            -f lavfi -i color=0x000000:size=32x32,format=gray16be \
            -filter_complex hstack=inputs=2                    \
            -frames:v 1 -pix_fmt gray16 sample_%03d.png
        """
        # fmt: on
        sample = get_sample(cmd)

        height, width = 32, 64
        shape = (1, height, width)

        hyp = _load_image(sample.path, filter_desc=None)
        ref = load_ref_image(sample.path, shape, dtype=np.uint16, filter_desc=None)
        np.testing.assert_array_equal(hyp, ref, strict=True)

        ffmpeg8 = get_ffmpeg_versions()["libavutil"][0] >= 60

        np.testing.assert_array_equal(hyp[..., :32], 65535 if ffmpeg8 else 65022)
        np.testing.assert_array_equal(hyp[..., 32:], 0 if ffmpeg8 else 256)

    def test_decode_image_16be_rgb24(self) -> None:
        """Can decode gray16 PNG image (16be) as rgb24"""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y                                 \
            -f lavfi -i color=white:size=32x32,format=gray16be \
            -f lavfi -i color=black:size=32x32,format=gray16be \
            -filter_complex hstack=inputs=2                    \
            -frames:v 1 -pix_fmt gray16 sample_%03d.png
        """
        # fmt: on
        sample = get_sample(cmd)

        height, width = 32, 64
        shape = (height, width, 3)

        hyp = _load_image(sample.path)
        ref = load_ref_image(sample.path, shape)
        np.testing.assert_array_equal(hyp, ref, strict=True)

        np.testing.assert_array_equal(hyp[:, :32, :], 255)
        np.testing.assert_array_equal(hyp[:, 32:, :], 0)

    def test_decode_image_yuvj422_native(self) -> None:
        """Can decode yuvj422p JPEG image as-is."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuvj422p -frames:v 1 sample.jpeg"
        sample = get_sample(cmd)

        shape = (1, 2 * 240, 320)
        hyp = _load_image(sample.path, filter_desc=None)
        ref = load_ref_image(sample.path, shape, filter_desc=None)

        # from PIL import Image
        # Image.fromarray(hyp[0]).save("hyp.png")
        # Image.fromarray(ref[0]).save("ref.png")
        # Image.fromarray(hyp[0]-ref[0]).save("diff.png")
        np.testing.assert_array_equal(hyp, ref, strict=True)

    def test_decode_image_yuvj422_as_rgb24(self) -> None:
        """Can decode yuvj422p JPEG image as rgb24."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuvj422p -frames:v 1 sample.jpeg"
        sample = get_sample(cmd)

        shape = (240, 320, 3)
        hyp = _load_image(sample.path, decode_config=_NEAREST)
        ref = load_ref_image(sample.path, shape)
        assert_rgb_close(hyp, ref)

    def test_decode_image_yuvj420p_native(self) -> None:
        """Can decode yuvj420p JPEG image as yuv420p"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 -pix_fmt yuvj420p sample.jpeg"
        sample = get_sample(cmd)

        w, h = 320, 240
        shape = (1, h + h // 2, w)

        hyp = _load_image(sample.path, filter_desc=None)
        ref = load_ref_image(sample.path, shape, filter_desc=None)

        # from PIL import Image
        # Image.fromarray(hyp[0]).save("hyp.png")
        # Image.fromarray(ref[0]).save("ref.png")
        # Image.fromarray(hyp[0]-ref[0]).save("diff.png")
        np.testing.assert_array_equal(hyp, ref, strict=True)

    def test_decode_image_yuvj420p_as_rgb24(self) -> None:
        """Can decode yuvj420p JPEG image as rgb24"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 -pix_fmt yuvj420p sample.jpeg"
        sample = get_sample(cmd)

        shape = (240, 320, 3)
        hyp = _load_image(sample.path, decode_config=_NEAREST)
        ref = load_ref_image(sample.path, shape)
        assert_rgb_close(hyp, ref)

    def test_decode_image_odd_size_as_rgb24(self) -> None:
        """With ``chroma_upsampling="nearest"``, JPEG images whose chroma
        width or height is odd are converted to rgb24 with SPDL's kernel: each
        pixel takes the nearest chroma sample, the last column and row
        included."""
        for pix_fmt, size, log2_chroma_h in [
            ("yuvj420p", "33x17", 1),
            ("yuvj420p", "32x17", 1),
            ("yuvj420p", "33x16", 1),
            ("yuvj420p", "1x1", 1),
            ("yuvj422p", "33x16", 0),
        ]:
            with self.subTest(pix_fmt=pix_fmt, size=size):
                cmd = (
                    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size} "
                    f"-frames:v 1 -pix_fmt {pix_fmt} sample.jpeg"
                )
                sample = get_sample(cmd)
                w, h = (int(v) for v in size.split("x"))
                planes = [
                    _load_image(sample.path, filter_desc=f"extractplanes={c}")
                    for c in "yuv"
                ]
                planes = [p[..., 0] for p in planes]
                ref = bt601_nearest_chroma_rgb(planes, 1, log2_chroma_h, True)
                hyp = _load_image(sample.path, decode_config=_NEAREST)
                self.assertEqual(hyp.shape, (h, w, 3))
                assert_rgb_close(hyp, ref, atol=1)

    @parameterized.expand(
        [
            ("yuvj420p", "320x240"),
            ("yuvj420p", "33x17"),
            ("yuvj420p", "32x17"),
            ("yuvj420p", "33x16"),
            ("yuvj420p", "5x5"),
            ("yuvj420p", "4x4"),
            ("yuvj420p", "1x1"),
            ("yuvj422p", "320x240"),
            ("yuvj422p", "33x16"),
            ("yuvj422p", "3x3"),
        ]
    )
    def test_decode_image_bilinear_as_rgb24(self, pix_fmt: str, size: str) -> None:
        """By default, JPEG images are converted to rgb24 as the reference
        JPEG decoder converts the decoded samples: the same bytes, for every
        decoding function, for even, odd and tiny sizes."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size} "
            f"-frames:v 1 -pix_fmt {pix_fmt} sample.jpeg"
        )
        sample = get_sample(cmd)
        planes = [
            _load_image(sample.path, filter_desc=f"extractplanes={c}")[..., 0]
            for c in "yuv"
        ]
        ref = jpeg_bilinear_rgb(planes, 1 if pix_fmt == "yuvj420p" else 0)
        bilinear = spdl.io.decode_config(chroma_upsampling="bilinear")
        frames = spdl.io.decode_packets(spdl.io.demux_image(sample.path))
        hyps = {
            "load_image": _load_image(sample.path),
            "load_image(bilinear)": _load_image(sample.path, decode_config=bilinear),
            "convert_frames": spdl.io.to_numpy(spdl.io.convert_frames(frames)),
            "load_image_batch": spdl.io.to_numpy(
                spdl.io.load_image_batch([sample.path], width=None, height=None)
            )[0],
        }
        for name, hyp in hyps.items():
            with self.subTest(name):
                np.testing.assert_array_equal(hyp, ref, strict=True)

    @parameterized.expand(
        [
            ("yuvj420p", "32x17"),
            ("yuvj420p", "33x16"),
            ("yuvj420p", "33x17"),
            ("yuvj420p", "500x375"),
            ("yuvj422p", "33x16"),
        ]
    )
    def test_convert_frames_native_odd_chroma_size(
        self, pix_fmt: str, size: str
    ) -> None:
        """`convert_frames` of JPEG frames from the decoder (no filter graph),
        whose chroma width or height is odd, gives the planes that the FFmpeg
        CLI gives, in rows of the image width. Zeros fill the last row."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size} "
            f"-frames:v 1 -pix_fmt {pix_fmt} sample.jpeg"
        )
        sample = get_sample(cmd)
        w = int(size.split("x")[0])
        planes = load_ref_image(sample.path, (-1,), filter_desc=None)
        ref = _rows_of_width(planes, w)

        def decode() -> spdl.io.ImageFrames:
            return spdl.io.decode_packets(
                spdl.io.demux_image(sample.path), filter_desc=None
            )

        hyp = spdl.io.to_numpy(spdl.io.convert_frames(decode()))
        batch = spdl.io.to_numpy(spdl.io.convert_frames([decode(), decode()]))

        np.testing.assert_array_equal(hyp, ref, strict=True)
        np.testing.assert_array_equal(batch, np.stack([ref, ref]), strict=True)

    def test_decode_image_metadata_without_filter_graph(self) -> None:
        """JPEG images that do not need the filter graph (it is not built) and
        those that need it (gray) have the time base and the timestamps of a
        filter graph that is always built."""
        for pix_fmt in ("yuvj420p", "gray"):
            with self.subTest(pix_fmt=pix_fmt):
                cmd = (
                    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=32x16 "
                    f"-frames:v 1 -pix_fmt {pix_fmt} sample.jpeg"
                )
                sample = get_sample(cmd)
                hyp: Any = spdl.io.load_image(sample.path, decode_config=_NEAREST)
                # The `null` filter keeps the filter graph.
                ref: Any = spdl.io.load_image(
                    sample.path, filter_desc="format=pix_fmts=rgb24,null"
                )
                assert_rgb_close(spdl.io.to_numpy(hyp), spdl.io.to_numpy(ref))
                self.assertEqual(hyp.metadata.time_base, ref.metadata.time_base)
                self.assertEqual(hyp.metadata.pts, ref.metadata.pts)
                frames = spdl.io.decode_packets(spdl.io.demux_image(sample.path))
                self.assertEqual(frames.metadata.time_base, ref.metadata.time_base)

    def test_decode_image_yuvj420p_as_rgb24_edge_values(self) -> None:
        """Can decode yuvj420p JPEG image as rgb24 at edge values"""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y                          \
            -f lavfi -i color=color=0xff0000:size=32x64 \
            -f lavfi -i color=color=0x00ff00:size=32x64 \
            -f lavfi -i color=color=0x0000ff:size=32x64 \
            -filter_complex hstack=inputs=3             \
            -frames:v 1 sample_%03d.jpeg
        """
        sample = get_sample(cmd)

        height, width = 64, 32
        shape = (height, 3*width, 3)
        hyp = _load_image(sample.path, decode_config=_NEAREST)
        ref = load_ref_image(sample.path, shape)
        assert_rgb_close(hyp, ref)

        # Extra check
        # Note:
        # FFmpeg 4.1 returns 0 while FFmpeg 6.0 returns 1
        # FFmpeg 4.1 returns 255 while FFmpeg 6.0 returns 254

        red, green, blue = hyp[:, :width], hyp[:, width:2*width], hyp[:, 2*width:]

        _assert_all_ge(red[..., 0], 254)
        _assert_all_le(red[..., 1], 1)
        np.testing.assert_array_equal(red[..., 2], 0)

        np.testing.assert_array_equal(green[..., 0], 0)
        _assert_all_ge(green[..., 1], 253)
        _assert_all_le(green[..., 2], 1)

        _assert_all_le(blue[..., 0], 1)
        _assert_all_le(blue[..., 1], 1)
        _assert_all_ge(blue[..., 2], 254)

    def test_decode_image_yuvj444p_native(self) -> None:
        """Can decode yuvj444p JPEG image as-is."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuvj444p -frames:v 1 sample.jpeg"
        sample = get_sample(cmd)

        shape = (3, 240, 320)
        hyp = _load_image(sample.path, filter_desc=None)
        ref = load_ref_image(sample.path, shape, filter_desc=None)

        # from PIL import Image
        # Image.fromarray(hyp[0]).save("hyp.png")
        # Image.fromarray(ref[0]).save("ref.png")
        # Image.fromarray(hyp[0]-ref[0]).save("diff.png")
        np.testing.assert_array_equal(hyp, ref, strict=True)

    def test_decode_image_yuvj444p_as_rgb24(self) -> None:
        """Can decode yuvj444p JPEG image as rgb24."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuvj444p -frames:v 1 sample.jpeg"
        sample = get_sample(cmd)

        shape = (240, 320, 3)
        hyp = _load_image(sample.path)
        ref = load_ref_image(sample.path, shape)
        assert_rgb_close(hyp, ref)

    def test_decode_image_nv12_native(self) -> None:
        """Can decode nv12 image as-is"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 -pix_fmt nv12 -f rawvideo sample.nv12"
        w, h = 320, 240
        sample = get_sample(cmd)

        hyp = spdl.io.to_numpy(
            spdl.io.load_image(
                sample.path,
                filter_desc=get_video_filter_desc(pix_fmt=None),
                demux_config=spdl.io.demux_config(
                    format="rawvideo",
                    format_options={
                        "pixel_format": "nv12",
                        "video_size": "320x240",
                    },
                ),
            )
        )

        shape = (1, h + h // 2, w)
        # fmt: off
        ref_cmd = [
            f"{FFMPEG_CLI}", "-hide_banner",
            "-f", "rawvideo",
            "-pixel_format", "nv12",
            "-video_size", "320x240",
            "-i", sample.path,
            "-f", "rawvideo", "pipe:"
        ]
        # fmt: on
        ref = load_ref_data(ref_cmd, shape)

        # from PIL import Image
        # Image.fromarray(hyp[0]).save("hyp.png")
        # Image.fromarray(ref[0]).save("ref.png")
        # Image.fromarray(hyp[0]-ref[0]).save("diff.png")
        np.testing.assert_array_equal(hyp, ref, strict=True)

    # This test fails with FFmpeg 4.4.2
    @unittest.skipIf(
        get_ffmpeg_versions()["libavutil"][0] < 57,
        "Test requires FFmpeg libavutil >= 57",
    )
    def test_decode_image_nv12_as_rgb24(self) -> None:
        """Can decode nv12 image as rgb24"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 -pix_fmt nv12 -f rawvideo sample.nv12"
        w, h = 320, 240
        sample = get_sample(cmd)

        hyp = spdl.io.to_numpy(
            spdl.io.load_image(
                sample.path,
                filter_desc=get_video_filter_desc(pix_fmt="rgb24"),
                demux_config=spdl.io.demux_config(
                    format="rawvideo",
                    format_options={
                        "pixel_format": "nv12",
                        "video_size": "320x240",
                    },
                ),
            )
        )

        shape = (h, w, 3)
        # fmt: off
        ref_cmd = [
            f"{FFMPEG_CLI}", "-hide_banner",
            "-f", "rawvideo",
            "-pixel_format", "nv12",
            "-video_size", "320x240",
            "-i", sample.path,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:"
        ]
        # fmt: on
        ref = load_ref_data(ref_cmd, shape)

        # from PIL import Image
        # Image.fromarray(hyp[0]).save("hyp.png")
        # Image.fromarray(ref[0]).save("ref.png")
        # Image.fromarray(hyp[0]-ref[0]).save("diff.png")
        np.testing.assert_array_equal(hyp, ref, strict=True)

    def test_crop_one_dimension(self) -> None:
        """Cropping one dimension keeps the other at its input size."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=64x48 "
            "-frames:v 1 sample_%03d.png"
        )
        image = _load_image(sample.path)

        desc = get_video_filter_desc(crop_width=32)
        np.testing.assert_array_equal(_load_image(sample.path, desc), image[:, 16:48])

        desc = get_video_filter_desc(crop_height=24)
        np.testing.assert_array_equal(_load_image(sample.path, desc), image[12:36])

    def test_truncated_header(self) -> None:
        """An image whose header is cut has the pixel format "none", and
        loading it fails because no frame is decoded."""
        for ext in ("jpg", "png"):
            sample = get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48 "
                f"-frames:v 1 sample.{ext}"
            )
            with open(sample.path, "rb") as f:
                data = f.read(20)
            with self.subTest(ext=ext):
                codec = spdl.io.demux_image(data).codec
                assert codec is not None
                self.assertEqual(codec.pix_fmt, "none")
                with self.assertRaisesRegex(RuntimeError, "No frame"):
                    spdl.io.load_image(data)


################################################################################
# Batch decoding
################################################################################


class TestLoadImageBatch(unittest.TestCase):
    def test_load_image_batch_native(self) -> None:
        """`load_image_batch` can decode series of images."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 32 sample_%03d.png"
        srcs = get_samples(cmd)

        n, h, w = 32, 240, 320
        buffer = spdl.io.load_image_batch(
            [src.path for src in srcs], width=None, height=None, pix_fmt=None
        )
        array = spdl.io.to_numpy(buffer)
        print(array.shape)
        self.assertEqual(array.shape, (n, h, w, 3))

        filter_desc = get_video_filter_desc(pix_fmt=None)
        for i in range(n):
            ref = load_ref_image(srcs[i].path, (h, w, 3), filter_desc=filter_desc)
            hyp = array[i]
            np.testing.assert_array_equal(hyp, ref, strict=True)

    def test_load_image_batch_native_edge_values(self) -> None:
        """`load_image_batch` can decode series of images."""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y                          \
            -f lavfi -i color=color=0xff0000:size=32x64 \
            -f lavfi -i color=color=0x00ff00:size=32x64 \
            -f lavfi -i color=color=0x0000ff:size=32x64 \
            -filter_complex hstack=inputs=3             \
            -frames:v 25 sample_%03d.png
        """
        # fmt: on
        srcs = get_samples(cmd)

        n, h, w = 25, 64, 32
        buffer = spdl.io.load_image_batch(
            [src.path for src in srcs], width=None, height=None, pix_fmt=None
        )
        arr = spdl.io.to_numpy(buffer)
        self.assertEqual(arr.shape, (n, h, 3 * w, 3))

        filter_desc = get_video_filter_desc(pix_fmt=None)
        for i in range(n):
            ref = load_ref_image(srcs[i].path, (h, w * 3, 3), filter_desc=filter_desc)
            hyp = arr[i]
            np.testing.assert_array_equal(hyp, ref, strict=True)

        left, middle, right = arr[..., :w, :], arr[..., w:-w, :], arr[..., -w:, :]
        # Red
        _assert_all_ge(left[..., 0], 252)
        np.testing.assert_array_equal(left[..., 1], 0)
        np.testing.assert_array_equal(left[..., 2], 0)

        # Green
        np.testing.assert_array_equal(middle[..., 0], 0)
        _assert_all_ge(middle[..., 1], 253)
        _assert_all_le(middle[..., 2], 1)

        # Blue
        np.testing.assert_array_equal(right[..., 0], 0)
        np.testing.assert_array_equal(right[..., 1], 0)
        _assert_all_ge(right[..., 2], 253)

    def test_batch_decode_image_handle_failure(self) -> None:
        """load_image_batch dismisses failures when strict=False."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 32 sample_%03d.jpg"
        srcs = get_samples(cmd)

        flist = ["NON_EXISTING_FILE.JPG", *[src.path for src in srcs]]

        buffer = spdl.io.load_image_batch(
            flist, width=None, height=None, pix_fmt=None, strict=False
        )
        self.assertEqual(buffer.__array_interface__["shape"], (32, 3, 240, 320))

        with self.assertRaises(RuntimeError):
            spdl.io.load_image_batch(
                flist, width=None, height=None, pix_fmt=None, strict=True
            )
