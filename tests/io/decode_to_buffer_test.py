# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding video and images straight into a buffer gives the same buffer as
decoding the frames and converting them, with any number of decoder threads."""

import unittest
from typing import Any
from unittest import mock

import numpy as np
import spdl.io
import torch
from parameterized import parameterized
from spdl.io import _core, _fuse, _sampling
from spdl.io.lib import _libspdl
from spdl.io.utils import get_ffmpeg_versions

from ..fixture import (
    assert_rgb_close,
    bilinear_rgb,
    bt601_nearest_chroma_rgb,
    FFMPEG_CLI,
    get_sample,
    RGB_ATOL_8BIT,
    RGB_ATOL_10BIT,
    SrcInfo,
)

# name -> (pixel format, codec, extra encoder options)
_CLIPS: dict[str, tuple[str, str, str]] = {
    "8bit": ("yuv420p", "libx264", "-bf 2 -colorspace bt709 -color_range tv"),
    "10bit": ("yuv420p10le", "libx264", "-colorspace bt709 -color_range pc"),
    "bt601_full": (
        "yuv420p",
        "libx264",
        "-colorspace smpte170m -color_range pc",
    ),
    "444": ("yuv444p", "libx264", "-colorspace bt470bg -color_range tv"),
}

_FILTERS: dict[str, str | None] = {
    "rgb": "format=pix_fmts=rgb24",
    "scale_crop_rgb": spdl.io.get_video_filter_desc(
        scale_width=160,
        scale_height=128,
        crop_width=128,
        crop_height=96,
        pix_fmt="rgb24",
    ),
    "native": None,
    "yuv420p": "format=pix_fmts=yuv420p",
}


# The samples, kept alive (their files are removed with them).
_SAMPLES: dict[str, SrcInfo] = {}


def _sample(name: str) -> str:
    if name not in _SAMPLES:
        pix_fmt, codec, extra = _CLIPS[name]
        _SAMPLES[name] = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            "-i testsrc2=size=320x240:rate=25 -frames:v 30 -g 12 "
            f"-c:v {codec} -pix_fmt {pix_fmt} {extra} sample.mp4"
        )
    return _SAMPLES[name].path


def _config(threads: int) -> spdl.io.DecodeConfig:
    return spdl.io.decode_config(decoder_options={"threads": str(threads)})


def _reference(path: str, filter_desc: str | None, **kwargs: Any) -> Any:
    """Decoding the frames on one thread, and converting them."""
    frames = spdl.io.decode_packets(
        spdl.io.demux_video(path, **kwargs),
        decode_config=_config(1),
        filter_desc=filter_desc,
    )
    return spdl.io.convert_frames(frames)


def _atol(clip: str) -> int:
    return RGB_ATOL_10BIT if clip == "10bit" else RGB_ATOL_8BIT


def _kernel_differs_from_filter_graph(clip: str, filter_name: str) -> bool:
    """For the chroma rows of 10-bit 4:2:0 frames, the kernel follows the
    bicubic filter of swscale, which the scale filter of FFmpeg 5 and later
    (libavfilter 8) uses. The scale filter of FFmpeg 4 uses the bilinear
    filter, whose values differ by more than ``RGB_ATOL_10BIT`` at the edges
    of colors."""
    return (
        clip == "10bit"
        and filter_name == "rgb"
        and get_ffmpeg_versions()["libavfilter"][0] < 8
    )


class TestDecodeToBuffer(unittest.TestCase):
    def assert_same(self, buffer: Any, ref: Any, atol: int = RGB_ATOL_8BIT) -> None:
        assert_rgb_close(spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), atol)
        self.assertEqual(buffer.metadata.pts, ref.metadata.pts)
        self.assertEqual(buffer.metadata.time_base, ref.metadata.time_base)

    @parameterized.expand(
        # `convert_frames` supports neither 10-bit nor 4:4:4 native frames.
        [
            (c, f)
            for c in _CLIPS
            for f in _FILTERS
            if not (c in ("10bit", "444") and f == "native")
        ]
    )
    def test_same_as_convert_frames(self, clip: str, filter_name: str) -> None:
        """The buffer and its timestamps equal converting the decoded frames,
        for 8-bit, 10-bit and color-tagged clips, with and without color
        conversion, crop and resize, and with 1, 2, 4 or automatic decoder
        threads."""
        if _kernel_differs_from_filter_graph(clip, filter_name):
            self.skipTest("The scale filter of FFmpeg 4 is bilinear.")
        path = _sample(clip)
        filter_desc = _FILTERS[filter_name]
        ref = _reference(path, filter_desc)
        for threads in (1, 2, 4, 0):
            with self.subTest(threads=threads):
                buffer = _core._decode_packets_to_buffer(
                    spdl.io.demux_video(path), _config(threads), filter_desc
                )
                self.assert_same(buffer, ref, _atol(clip))
                frames = spdl.io.decode_packets(
                    spdl.io.demux_video(path),
                    decode_config=_config(threads),
                    filter_desc=filter_desc,
                )
                self.assert_same(spdl.io.convert_frames(frames), ref)

    def test_window_and_num_frames(self) -> None:
        """A time window and `num_frames` limit the frames the same way."""
        path = _sample("8bit")
        filter_desc = _FILTERS["rgb"]
        ref = _reference(path, filter_desc, timestamp=(0.3, 0.7))
        buffer = _core._decode_packets_to_buffer(
            spdl.io.demux_video(path, timestamp=(0.3, 0.7)), None, filter_desc
        )
        self.assert_same(buffer, ref)
        packets = spdl.io.demux_video(path)
        assert filter_desc is not None and packets.codec is not None
        frames = spdl.io.decode_packets(
            packets.clone(), filter_desc=filter_desc, num_frames=7
        )
        buffer = _libspdl._decode_packets_to_buffer(
            packets,
            filter_desc=_core._resolve_filter_graph(filter_desc, packets.codec),
            num_frames=7,
        )
        self.assert_same(buffer, spdl.io.convert_frames(frames))

    def test_frame_dropping_filter(self) -> None:
        """A filter that drops most frames gives the same buffer, without the
        memory of the frames it dropped."""
        path = _sample("8bit")
        filter_desc = "fps=5,format=pix_fmts=rgb24"
        ref = _reference(path, filter_desc)
        buffer = _core._decode_packets_to_buffer(
            spdl.io.demux_video(path), None, filter_desc
        )
        self.assert_same(buffer, ref)
        self.assertLess(spdl.io.to_numpy(buffer).shape[0], 30)

    def test_load_video(self) -> None:
        """`load_video` decodes into the buffer, with the same result."""
        if _kernel_differs_from_filter_graph("10bit", "rgb"):
            self.skipTest("The scale filter of FFmpeg 4 is bilinear.")
        path = _sample("10bit")
        ref = _reference(path, spdl.io.get_video_filter_desc())
        self.assert_same(spdl.io.load_video(path), ref, RGB_ATOL_10BIT)

    def test_bilinear_video(self) -> None:
        """By default, 8-bit video frames are within 1 of the bilinear chroma
        of the decoded planes at the stream's chroma location (H.264 without
        one: the columns cosited, the rows centered), converted with the
        stream's matrix and range in floating point. Decoding the frames and
        converting them gives the same bytes."""
        path = _sample("8bit")
        hyp = spdl.io.to_numpy(spdl.io.load_video(path))
        frames = spdl.io.decode_packets(spdl.io.demux_video(path))
        np.testing.assert_array_equal(
            spdl.io.to_numpy(spdl.io.convert_frames(frames)), hyp, strict=True
        )
        planes = [
            spdl.io.to_numpy(spdl.io.load_video(path, filter_desc=f"extractplanes={c}"))
            for c in "yuv"
        ]
        for i in range(hyp.shape[0]):
            ref = bilinear_rgb(
                [p[i, ..., 0] for p in planes], 1, True, False, 0.2126, 0.0722, False, 8
            )
            assert_rgb_close(hyp[i], ref, atol=1)

    def test_odd_size_video(self) -> None:
        """With ``chroma_upsampling="nearest"``, the frames of an 8-bit 4:2:0
        video with an odd width and height are converted with SPDL's kernel:
        each pixel takes the nearest chroma sample, the last column and row
        included."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=33x17:rate=25 "
            "-frames:v 4 -pix_fmt yuv420p -c:v ffv1 sample.nut"
        )
        sample = get_sample(cmd)
        nearest = spdl.io.decode_config(chroma_upsampling="nearest")
        hyp = spdl.io.to_numpy(spdl.io.load_video(sample.path, decode_config=nearest))
        self.assertEqual(hyp.shape, (4, 17, 33, 3))
        planes = [
            spdl.io.to_numpy(
                spdl.io.load_video(sample.path, filter_desc=f"extractplanes={c}")
            )
            for c in "yuv"
        ]
        for i in range(4):
            ref = bt601_nearest_chroma_rgb([p[i, ..., 0] for p in planes], 1, 1, False)
            assert_rgb_close(hyp[i], ref, atol=1)

    def test_fused(self) -> None:
        """A fused decoding and conversion decodes into the buffer when nothing
        else uses the frames, with the same result."""
        path = _sample("8bit")
        ref = _reference(path, spdl.io.get_video_filter_desc())

        def run(src: str) -> spdl.io.CPUBuffer:
            frames = spdl.io.decode_packets(spdl.io.demux_video(src))
            return spdl.io.convert_frames(frames)

        def run_and_query(src: str) -> tuple[spdl.io.CPUBuffer, list[int]]:
            frames = spdl.io.decode_packets(spdl.io.demux_video(src))
            # Before the conversion, which consumes the frames.
            pts = frames.metadata.pts
            return spdl.io.convert_frames(frames), pts

        fused = spdl.io.fuse(run)
        for _ in range(3):
            self.assert_same(fused(path), ref)
        buffer, pts = spdl.io.fuse(run_and_query)(path)
        self.assert_same(buffer, ref)
        self.assertEqual(list(pts), list(ref.metadata.pts))

    @parameterized.expand(
        [
            (c, f)
            for c in _CLIPS
            for f in _FILTERS
            if not (c in ("10bit", "444") and f == "native")
        ]
        + [("8bit", "fps")]
    )
    def test_sampled_same_as_convert_frames(self, clip: str, filter_name: str) -> None:
        """Decoding selected frames into the buffer (repeated, reordered by
        overlapping clips, or by time) gives the buffer of converting the
        selected frames, with any number of decoder threads, with one pass or
        several groups."""
        if _kernel_differs_from_filter_graph(clip, filter_name):
            self.skipTest("The scale filter of FFmpeg 4 is bilinear.")
        path = _sample(clip)
        desc = (
            "fps=5,format=pix_fmts=rgb24"
            if filter_name == "fps"
            else _FILTERS[filter_name]
        )
        configs: list[Any] = [
            [0, 5, 5, 17, 29],
            [0, 1, 2, 12, 13, 25],
            spdl.io.TimestampSampling([0.1, 0.5, 0.9]),
            spdl.io.ClipSampling(4, 12, policy="regular"),
        ]
        if filter_name == "fps":
            configs = [[0, 5, 17, 29]]
        for threads in (1, 2, 0):
            for config in configs:
                with self.subTest(threads=threads, config=config):
                    packets = spdl.io.demux_video(path)
                    codec = packets.codec
                    assert codec is not None
                    graph = (
                        None
                        if desc is None
                        else _core._resolve_filter_graph(desc, codec)
                    )
                    indices = _sampling._resolve_sampling(packets, config)
                    kwargs: dict[str, Any] = {
                        "decode_config": _config(threads),
                        "filter_desc": graph,
                    }
                    frames = _libspdl._decode_frames_at(
                        packets.clone(), indices, **kwargs
                    )
                    ref = spdl.io.convert_frames(frames)
                    buffer = _libspdl._decode_frames_at_to_buffer(
                        packets, indices, **kwargs
                    )
                    self.assert_same(buffer, ref, _atol(clip))

    def test_sampled_fused(self) -> None:
        """A fused `sample_decode_video` and batch conversion decodes into the
        buffer, with the eager result: the same data, and one metadata entry
        per frame."""
        path = _sample("8bit")
        configs: list[Any] = [
            spdl.io.ClipSampling(4, 12, policy="regular"),
            spdl.io.IndexSampling([0, 3, 3, 9], frame_rate=12),
        ]
        for config in configs:

            def run(src: str, config: Any = config) -> spdl.io.CPUBuffer:
                frames = spdl.io.sample_decode_video(
                    spdl.io.demux_video(src), sampling_config=config
                )
                return spdl.io.convert_frames(frames)

            ref = run(path)
            fused = spdl.io.fuse(run)
            merged: list[str] = []
            original = _fuse._decode_to_buffer

            def merge(
                *args: Any, original: Any = original, merged: list[str] = merged
            ) -> Any:
                ret = original(*args)
                merged.extend(op for op, *_ in ret)
                return ret

            with (
                self.subTest(config=config),
                mock.patch.object(_fuse, "_decode_to_buffer", merge),
            ):
                for _ in range(3):
                    buffer = fused(path)
                    assert_rgb_close(spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref))
                    # One entry per frame (batch metadata).
                    metadata: Any = buffer.metadata
                    ref_metadata: Any = ref.metadata
                    self.assertEqual(
                        [(m.pts, m.time_base) for m in metadata],
                        [(m.pts, m.time_base) for m in ref_metadata],
                    )
            self.assertIn("sample_decode", merged)
            self.assertNotIn("convert", merged)

    def test_merge(self) -> None:
        """Only a video or image decoding whose frames have no other use is
        merged with their conversion."""
        for media in ("video", "image"):
            with self.subTest(media=media):
                merged = _fuse._decode_to_buffer(
                    [
                        ("decode", {"media": media, "src": 0, "out": 1}, [0], [1]),
                        (
                            "convert",
                            {
                                "media": media,
                                "srcs": [1],
                                "out": 2,
                                "batch": False,
                                "storage": None,
                            },
                            [1],
                            [2],
                        ),
                    ],
                    {1},
                )
                self.assertEqual(
                    merged,
                    [
                        (
                            "decode",
                            {
                                "media": media,
                                "src": 0,
                                "out": 2,
                                "to_buffer": True,
                                "storage": None,
                                "dest": None,
                            },
                            [0],
                            [2],
                        )
                    ],
                )
        decode = ("decode", {"media": "video", "src": 0, "out": 1}, [0], [1])
        convert: Any = (
            "convert",
            {"media": "video", "srcs": [1], "out": 2, "batch": False, "storage": None},
            [1],
            [2],
        )
        # The decoding writes into the storage of the conversion.
        storage = object()
        with_storage = ("convert", {**convert[1], "storage": storage}, [1], [2])
        self.assertIs(
            _fuse._decode_to_buffer([decode, with_storage], {1})[0][1]["storage"],
            storage,
        )
        sampled = ("sample_decode", {"src": 0, "outs": [1, 2]}, [0], [1, 2])
        batch: Any = (
            "convert",
            {
                "media": "image",
                "srcs": [1, 2],
                "out": 3,
                "batch": True,
                "storage": None,
            },
            [1, 2],
            [3],
        )
        self.assertEqual(
            _fuse._decode_to_buffer([sampled, batch], {1, 2}),
            [
                (
                    "sample_decode",
                    {
                        "src": 0,
                        "outs": [3],
                        "to_buffer": True,
                        "num_frames": 2,
                        "storage": None,
                        "dest": None,
                    },
                    [0],
                    [3],
                )
            ],
        )
        # All the frames of `AllFrames`, as one video frames value.
        listed = ("sample_decode", {"src": 0, "outs": [1], "as_video": True}, [0], [1])
        listed_convert: Any = (
            "convert",
            {**convert[1], "per_frame_metadata": True},
            [1],
            [2],
        )
        self.assertEqual(
            _fuse._decode_to_buffer([listed, listed_convert], {1}),
            [
                (
                    "sample_decode",
                    {
                        "src": 0,
                        "outs": [2],
                        "as_video": True,
                        "to_buffer": True,
                        "num_frames": 0,
                        "storage": None,
                        "dest": None,
                    },
                    [0],
                    [2],
                )
            ],
        )
        # Not all the frames, or not in order.
        for srcs in ([1], [2, 1]):
            partial = (
                "convert",
                {**batch[1], "srcs": srcs},
                srcs,
                [3],
            )
            with self.subTest(srcs=srcs):
                self.assertEqual(
                    _fuse._decode_to_buffer([sampled, partial], {1, 2}),
                    [sampled, partial],
                )
        query = ("query", {"src": 1, "out": 3}, [1], [3])
        for ops, dead in (
            ([decode, convert], set()),  # The frames are used later.
            ([decode, convert, query], {1}),  # The frames are queried.
            ([convert], {1}),  # The frames were decoded earlier.
        ):
            self.assertEqual(_fuse._decode_to_buffer(ops, dead), ops)


# name -> (size, pixel format, file extension) of one image.
_IMAGES: dict[str, tuple[str, str, str]] = {
    "yuvj420p": ("96x64", "yuvj420p", "jpeg"),
    "yuvj422p": ("96x64", "yuvj422p", "jpeg"),
    "yuvj444p": ("96x64", "yuvj444p", "jpeg"),
    "yuvj420p_odd": ("97x65", "yuvj420p", "jpeg"),
    "rgb24_png": ("96x64", "rgb24", "png"),
    "gray_png": ("96x64", "gray", "png"),
}

_IMAGE_FILTERS: dict[str, str | None] = {
    "rgb": "format=pix_fmts=rgb24",
    "scale_rgb": spdl.io.get_video_filter_desc(
        scale_width=48, scale_height=32, pix_fmt="rgb24"
    ),
    "native": None,
}


def _image(name: str) -> str:
    if name not in _SAMPLES:
        size, pix_fmt, ext = _IMAGES[name]
        _SAMPLES[name] = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size={size} "
            f"-frames:v 1 -pix_fmt {pix_fmt} sample.{ext}"
        )
    return _SAMPLES[name].path


class TestDecodeImageToBuffer(unittest.TestCase):
    @parameterized.expand([(i, f) for i in _IMAGES for f in _IMAGE_FILTERS])
    def test_same_as_convert_frames(self, image: str, filter_name: str) -> None:
        """The buffer of an image, its shape and its metadata equal converting
        the decoded frame: JPEG images that are converted straight into the
        buffer, and those that take the filter graph (odd sizes, PNG, resize,
        no conversion)."""
        path = _image(image)
        filter_desc = _IMAGE_FILTERS[filter_name]
        ref: Any = spdl.io.convert_frames(
            spdl.io.decode_packets(spdl.io.demux_image(path), filter_desc=filter_desc)
        )
        buffer: Any = _core._decode_packets_to_buffer(
            spdl.io.demux_image(path), None, filter_desc
        )
        np.testing.assert_array_equal(
            spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
        )
        self.assertEqual(buffer.metadata.pts, ref.metadata.pts)
        self.assertEqual(buffer.metadata.time_base, ref.metadata.time_base)

    def test_load_image(self) -> None:
        """`load_image` decodes straight into the buffer: its eager steps,
        and the fused and cached program."""
        path = _image("yuvj420p")
        ref = spdl.io.convert_frames(spdl.io.decode_packets(spdl.io.demux_image(path)))
        eager = spdl.io.load_image.__wrapped__  # type: ignore[attr-defined]
        with mock.patch.object(
            _core,
            "_decode_packets_to_buffer",
            wraps=_core._decode_packets_to_buffer,
        ) as to_buffer:
            buffer = eager(path)
        to_buffer.assert_called_once()
        np.testing.assert_array_equal(
            spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
        )

        merged: list[Any] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            merged.extend(ret)
            return ret

        _fuse._clear_caches()
        with mock.patch.object(_fuse, "_decode_to_buffer", side_effect=merge):
            # The first call runs eagerly, the second traces the program, and
            # the third runs the cached program.
            buffers = [spdl.io.load_image(path) for _ in range(3)]
        self.assertIn(
            ("decode", True),
            [(op, kw.get("to_buffer")) for op, kw, _, _ in merged],
        )
        for buffer in buffers:
            np.testing.assert_array_equal(
                spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
            )

    @parameterized.expand([("yuvj420p",), ("rgb24_png",)])
    def test_storage(self, image: str) -> None:
        """With a storage, an image is written straight into the storage (JPEG
        with the direct conversion, PNG through the filter graph), with the same
        result as without a storage. A storage that is too small raises
        `ValueError` with the bytes of the output and of the storage."""
        path = _image(image)
        packets = spdl.io.demux_image(path)
        assert packets.codec is not None
        desc = _core._resolve_filter_graph("format=pix_fmts=rgb24", packets.codec)

        def decode(storage: Any) -> Any:
            return _libspdl._decode_packets_to_buffer(
                packets.clone(), filter_desc=desc, storage=storage
            )

        ref = decode(None)
        nbytes = _nbytes(ref)
        for extra in (0, 1000):
            with self.subTest(extra=extra):
                storage = spdl.io.cpu_storage(nbytes + extra, pin_memory=False)
                # Before decoding: it writes into the storage.
                address = _storage_address(storage)
                buffer = decode(storage)
                self.assertEqual(_address(buffer), address)
                np.testing.assert_array_equal(
                    spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
                )
        storage = spdl.io.cpu_storage(nbytes - 1, pin_memory=False)
        with self.assertRaises(ValueError) as cm:
            decode(storage)
        self.assertIs(type(cm.exception), ValueError)
        self.assertEqual(
            str(cm.exception),
            f"storage is too small: the output needs {nbytes} bytes, "
            f"but storage has {nbytes - 1} bytes",
        )

    def test_fused_storage(self) -> None:
        """A fused image decoding and conversion with a storage decodes into the
        buffer (no conversion operation), in the storage."""
        path = _image("yuvj420p")

        def run(src: str, storage: Any) -> Any:
            frames = spdl.io.decode_packets(spdl.io.demux_image(src))
            return spdl.io.convert_frames(frames, storage=storage)

        ref = run(path, None)
        storage = spdl.io.cpu_storage(_nbytes(ref), pin_memory=False)
        address = _storage_address(storage)
        ops: list[str] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            ops.extend(op for op, *_ in ret)
            return ret

        with mock.patch.object(_fuse, "_decode_to_buffer", merge):
            buffer = spdl.io.fuse(run)(path, storage)
        self.assertNotIn("convert", ops)
        self.assertEqual(_address(buffer), address)
        np.testing.assert_array_equal(
            spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
        )


def _address(buffer: Any) -> int:
    return spdl.io.to_numpy(buffer).__array_interface__["data"][0]


def _storage_address(storage: Any) -> int:
    """The address of the data of ``storage``."""
    return _address(spdl.io.convert_array(np.zeros(1, np.int64), storage=storage))


def _nbytes(buffer: Any) -> int:
    return spdl.io.to_numpy(buffer).nbytes


def _decode_all(src: str, storage: Any = None) -> spdl.io.CPUBuffer:
    frames = spdl.io.decode_packets(spdl.io.demux_video(src))
    return spdl.io.convert_frames(frames, storage=storage)


def _sample_clips(src: str, storage: Any = None) -> spdl.io.CPUBuffer:
    frames = spdl.io.sample_decode_video(
        spdl.io.demux_video(src),
        sampling_config=spdl.io.ClipSampling(4, 12, policy="regular"),
    )
    return spdl.io.convert_frames(frames, storage=storage)


def _sample_all(src: str, storage: Any = None) -> spdl.io.CPUBuffer:
    frames = spdl.io.sample_decode_video(
        spdl.io.demux_video(src), sampling_config=spdl.io.AllFrames(frame_rate=10)
    )
    return spdl.io.convert_frames(frames, storage=storage)


_FUSED: dict[str, Any] = {
    "decode": _decode_all,
    "sample_clips": _sample_clips,
    "sample_all": _sample_all,
}


class TestDecodeToStorage(unittest.TestCase):
    """With a custom storage, the frames are written straight into the storage,
    with the same result as without a storage."""

    def run_fused(self, name: str, storage: Any) -> tuple[Any, list[str]]:
        """The buffer of the fused function, and the operations of its plan."""
        ops: list[str] = []
        original = _fuse._decode_to_buffer

        def merge(*args: Any) -> Any:
            ret = original(*args)
            ops.extend(op for op, *_ in ret)
            return ret

        fn = _FUSED[name]
        with mock.patch.object(_fuse, "_decode_to_buffer", merge):
            buffer = spdl.io.fuse(lambda src: fn(src, storage))(_sample("8bit"))
        return buffer, ops

    def assert_same(self, buffer: Any, ref: Any) -> None:
        np.testing.assert_array_equal(
            spdl.io.to_numpy(buffer), spdl.io.to_numpy(ref), strict=True
        )
        metadata: Any = buffer.metadata
        ref_metadata: Any = ref.metadata
        if isinstance(ref_metadata, list):
            self.assertEqual(
                [(m.pts, m.time_base) for m in metadata],
                [(m.pts, m.time_base) for m in ref_metadata],
            )
        else:
            self.assertEqual(metadata.pts, ref_metadata.pts)
            self.assertEqual(metadata.time_base, ref_metadata.time_base)

    @parameterized.expand([(n,) for n in _FUSED])
    def test_fused(self, name: str) -> None:
        """A fused decoding and conversion with a storage merges as without a
        storage: the buffer is in the storage, and is the same."""
        ref, ref_ops = self.run_fused(name, None)
        self.assertNotIn("convert", ref_ops)
        # Exactly the size of the buffer, and larger.
        for extra in (0, 1000):
            with self.subTest(extra=extra):
                storage = spdl.io.cpu_storage(_nbytes(ref) + extra, pin_memory=False)
                address = _storage_address(storage)
                for _ in range(2):
                    buffer, ops = self.run_fused(name, storage)
                    self.assertEqual(ops, ref_ops)
                    self.assertEqual(_address(buffer), address)
                    self.assert_same(buffer, ref)

    def assert_too_small(self, fn: Any, needed: int, available: int) -> None:
        """``fn`` raises ``ValueError`` (exactly) with the bytes of the output
        and of the storage."""
        with self.assertRaises(ValueError) as cm:
            fn()
        self.assertIs(type(cm.exception), ValueError)
        self.assertEqual(
            str(cm.exception),
            f"storage is too small: the output needs {needed} bytes, "
            f"but storage has {available} bytes",
        )

    @parameterized.expand([(n,) for n in _FUSED])
    def test_too_small(self, name: str) -> None:
        """A storage that is too small raises `ValueError` with the bytes of
        the output and of the storage. (When the fused execution fails, the
        function runs again without fusion, which raises the same error.)"""
        ref, _ = self.run_fused(name, None)
        needed = _nbytes(ref)
        storage = spdl.io.cpu_storage(needed - 1, pin_memory=False)
        self.assert_too_small(lambda: self.run_fused(name, storage), needed, needed - 1)

    def test_frame_past_the_storage(self) -> None:
        """When the number of frames is known only from the decoding, the frames
        that do not fit in the storage are not written, and the decoding raises
        the same error, with the bytes of the whole output."""
        path = _sample("8bit")
        packets = spdl.io.demux_video(path)
        assert packets.codec is not None
        desc = _core._resolve_filter_graph("format=pix_fmts=rgb24", packets.codec)
        frame_bytes = 320 * 240 * 3
        for size in (30 * frame_bytes - 1, 2 * frame_bytes + 1, 1):
            with self.subTest(size=size):
                storage = spdl.io.cpu_storage(size, pin_memory=False)
                self.assert_too_small(
                    lambda storage=storage: _libspdl._decode_packets_to_buffer(
                        packets.clone(), filter_desc=desc, storage=storage
                    ),
                    30 * frame_bytes,
                    size,
                )

    def test_eager(self) -> None:
        """Decoding all the frames or selected frames into a buffer, with a
        pixel format conversion (direct) or another filter, with a storage,
        gives the same buffer as without one, in the storage."""
        path = _sample("8bit")
        indices = [0, 5, 5, 17, 29]
        for filter_name in ("rgb", "scale_crop_rgb"):
            for threads in (1, 0):
                packets = spdl.io.demux_video(path)
                assert packets.codec is not None
                desc = _FILTERS[filter_name]
                assert desc is not None
                kwargs: dict[str, Any] = {
                    "decode_config": _config(threads),
                    "filter_desc": _core._resolve_filter_graph(desc, packets.codec),
                }
                decoders = {
                    "all": lambda storage, p=packets, kw=kwargs: (
                        _libspdl._decode_packets_to_buffer(
                            p.clone(), storage=storage, **kw
                        )
                    ),
                    "selected": lambda storage, p=packets, kw=kwargs: (
                        _libspdl._decode_frames_at_to_buffer(
                            p.clone(), indices, storage=storage, **kw
                        )
                    ),
                }
                for name, decode in decoders.items():
                    with self.subTest(
                        filter=filter_name, threads=threads, decoder=name
                    ):
                        ref = decode(None)
                        storage = spdl.io.cpu_storage(_nbytes(ref), pin_memory=False)
                        address = _storage_address(storage)
                        buffer = decode(storage)
                        self.assertEqual(_address(buffer), address)
                        self.assert_same(buffer, ref)

    @unittest.skipUnless(torch.cuda.is_available(), "Pinned memory needs a GPU.")
    def test_pinned(self) -> None:
        """A pinned storage works the same."""
        ref, _ = self.run_fused("decode", None)
        storage = spdl.io.cpu_storage(_nbytes(ref), pin_memory=True)
        address = _storage_address(storage)
        buffer, ops = self.run_fused("decode", storage)
        self.assertNotIn("convert", ops)
        self.assertEqual(_address(buffer), address)
        self.assert_same(buffer, ref)
