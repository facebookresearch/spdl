# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`NvDecDecoder` gives the results of its previous, per-thread implementation."""

import unittest
from collections.abc import Callable
from typing import Any

import spdl.io
import spdl.io.utils
import torch
from spdl.io._composite import _packet_stream
from spdl.io.lib import _libspdl, _libspdl_cuda

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")

DEFAULT_CUDA = 0

_CLIPS = [
    ("h264", "-c:v libx264 -g 30 -bf 3 sample.mp4"),
    ("hevc", "-c:v libx265 -x265-params bframes=4 sample.mp4"),
    ("vp9", "-c:v libvpx-vp9 sample.webm"),
]


def _make_clip(encode: str, size: str = "320x240") -> SrcInfo:
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size},format=yuv420p "
        f"-frames:v 75 {encode}"
    )


def _legacy(cfg: spdl.io.CUDAConfig, codec: spdl.io.VideoCodec, **params: int) -> Any:
    decoder = _libspdl_cuda.make_nvdec_decoder()  # type: ignore[attr-defined]
    decoder.init_decoder(cfg, codec, **params)
    return decoder


def _current(cfg: spdl.io.CUDAConfig, codec: spdl.io.VideoCodec, **params: int) -> Any:
    decoder = spdl.io.NvDecDecoder()
    decoder.init_decoder(cfg, codec, **params)
    return decoder


_IMPLS: list[Callable[..., Any]] = [_legacy, _current]


def _streaming(
    make: Callable[..., Any], path: str, num_frames: int, **params: int
) -> list[list[spdl.io.CUDABuffer]]:
    """The batches of each call: one list per chunk, then the flush."""
    cfg = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    demuxer = spdl.io.Demuxer(path)
    decoder = make(cfg, demuxer.video_codec, **params)
    decoder.init_buffer(num_frames)  # pyre-ignore[16]
    calls = [
        list(decoder.streaming_decode_packets(packets))  # pyre-ignore[16]
        for packets in _packet_stream(demuxer, num_frames)
    ]
    return calls + [list(decoder.flush())]  # pyre-ignore[16]


class TestNvDecDecoderEquivalence(unittest.TestCase):
    def _assert_same(
        self, hyp: list[spdl.io.CUDABuffer], ref: list[spdl.io.CUDABuffer]
    ) -> None:
        self.assertEqual(len(hyp), len(ref))
        for h, r in zip(hyp, ref, strict=True):
            self.assertTrue(torch.equal(spdl.io.to_torch(h), spdl.io.to_torch(r)))
            assert h.metadata is not None and r.metadata is not None
            self.assertEqual(h.metadata.pts, r.metadata.pts)

    def test_streaming(self) -> None:
        """The same batches, for each codec and batch size."""
        for codec, encode in _CLIPS:
            clip = _make_clip(encode)
            for num_frames in (1, 8, 32):
                with self.subTest(codec=codec, num_frames=num_frames):
                    ref = _streaming(_legacy, clip.path, num_frames)
                    hyp = _streaming(_current, clip.path, num_frames)
                    self._assert_same(sum(hyp, []), sum(ref, []))
                    # Each call can yield a batch one call earlier or later:
                    # the packets are marked as whole pictures, which changes
                    # when the parser outputs a picture.
                    self.assertEqual(len(hyp), len(ref))

    def test_streaming_crop_and_scale(self) -> None:
        """Same batches with cropping and scaling, and with a size of 0."""
        clip = _make_clip(_CLIPS[0][1])
        for params in (
            {"crop_left": 100, "crop_top": 40, "crop_right": 50, "crop_bottom": 80},
            {"scale_width": 160, "scale_height": 120},
            {"scale_width": 0},
        ):
            with self.subTest(params=params):
                ref = _streaming(_legacy, clip.path, 8, **params)
                hyp = _streaming(_current, clip.path, 8, **params)
                self._assert_same(sum(hyp, []), sum(ref, []))

    def test_decode_packets(self) -> None:
        """Same NV12 frames for a clip, a time window, cropping and scaling."""
        cfg = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        for codec, encode in _CLIPS:
            clip = _make_clip(encode)
            for window, params in (
                (None, {}),
                ((1.0, 2.0), {}),
                (
                    None,
                    {
                        "crop_left": 100,
                        "crop_right": 50,
                        "scale_width": 80,
                        "scale_height": 60,
                    },
                ),
            ):
                with self.subTest(codec=codec, window=window, params=params):
                    outputs = []
                    for make in _IMPLS:
                        bsf = (
                            f"{codec}_mp4toannexb"
                            if codec in ("h264", "hevc")
                            else None
                        )
                        packets = spdl.io.demux_video(
                            clip.path, timestamp=window, bsf=bsf
                        )
                        assert packets.codec is not None
                        outputs.append(
                            make(cfg, packets.codec, **params).decode_packets(packets)
                        )  # pyre-ignore[16]
                    self._assert_same([outputs[1]], [outputs[0]])

    def test_flush_twice_and_reuse(self) -> None:
        """Flushing twice yields nothing more, and the decoder decodes a new
        stream after a flush."""
        clip = _make_clip(_CLIPS[0][1])
        cfg = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        results = []
        for make in _IMPLS:
            demuxer = spdl.io.Demuxer(clip.path)
            decoder = make(cfg, demuxer.video_codec)
            decoder.init_buffer(8)  # pyre-ignore[16]
            counts = []
            for _ in range(2):
                n = sum(
                    len(list(decoder.streaming_decode_packets(p)))
                    for p in _packet_stream(spdl.io.Demuxer(clip.path), 8)
                )  # pyre-ignore[16]
                counts += [
                    n,
                    len(list(decoder.flush())),
                    len(list(decoder.flush())),
                ]  # pyre-ignore[16]
            results.append(counts)
        self.assertEqual(results[1], results[0])

    def _same_error(self, case: Callable[[Callable[..., Any]], object]) -> None:
        types = []
        for make in _IMPLS:
            with self.assertRaises(Exception) as cm:
                case(make)
            types.append(type(cm.exception))
        self.assertIs(types[1], types[0])

    def _setup(self) -> tuple[str, spdl.io.CUDAConfig, spdl.io.VideoCodec]:
        clip = _make_clip(_CLIPS[0][1])
        self._clip = clip
        return (
            clip.path,
            spdl.io.cuda_config(device_index=DEFAULT_CUDA),
            spdl.io.Demuxer(clip.path).video_codec,
        )

    def test_error_invalid_options(self) -> None:
        """A negative crop and an odd size raise the same error at init."""
        _, cfg, codec = self._setup()
        self._same_error(lambda make: make(cfg, codec, crop_top=-2))
        self._same_error(lambda make: make(cfg, codec, scale_height=121))

    def test_error_crop_larger_than_frame(self) -> None:
        """A crop larger than the frame raises the same error when decoding."""
        path, cfg, codec = self._setup()

        def case(make: Callable[..., Any]) -> None:
            decoder = make(cfg, codec, crop_left=200, crop_right=200)
            decoder.init_buffer(8)  # pyre-ignore[16]
            for p in _packet_stream(spdl.io.Demuxer(path), 8):
                list(decoder.streaming_decode_packets(p))  # pyre-ignore[16]

        self._same_error(case)

    def test_error_no_init_buffer(self) -> None:
        """Streaming without `init_buffer` raises the same error."""
        path, cfg, codec = self._setup()

        def case(make: Callable[..., Any]) -> None:
            decoder = make(cfg, codec)
            packets = next(iter(_packet_stream(spdl.io.Demuxer(path), 8)))
            list(decoder.streaming_decode_packets(packets))  # pyre-ignore[16]

        self._same_error(case)

    def test_error_streaming_after_decode_packets(self) -> None:
        """Streaming after `decode_packets` needs `init_buffer` again."""
        path, cfg, codec = self._setup()

        def case(make: Callable[..., Any]) -> None:
            decoder = make(cfg, codec)
            decoder.init_buffer(8)  # pyre-ignore[16]
            packets = spdl.io.apply_bsf(spdl.io.demux_video(path), "h264_mp4toannexb")
            decoder.decode_packets(packets)  # pyre-ignore[16]
            chunk = next(iter(_packet_stream(spdl.io.Demuxer(path), 8)))
            list(decoder.streaming_decode_packets(chunk))  # pyre-ignore[16]

        self._same_error(case)

    def test_error_flush_without_init_buffer(self) -> None:
        """Flushing without `init_buffer` raises the internal error of
        streaming without it. (The previous implementation crashed.)"""
        _, cfg, codec = self._setup()
        with self.assertRaises(_libspdl.InternalError):
            list(_current(cfg, codec).flush())  # pyre-ignore[16]
