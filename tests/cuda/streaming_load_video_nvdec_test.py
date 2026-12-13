# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import spdl.io
import spdl.io.utils
import torch
from spdl.io._composite import _packet_stream
from spdl.io.lib import _libspdl_cuda

from ..fixture import FFMPEG_CLI, get_sample, SrcInfo

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest("SPDL is not compiled with NVCODEC support")


DEFAULT_CUDA: int = 0


def _get_h264_sample() -> SrcInfo:
    cmd = (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i "
        "testsrc,format=yuv420p -frames:v 100 sample.mp4"
    )
    return get_sample(cmd)


class TestStreamingLoadVideoNvdec(unittest.TestCase):
    def test_streaming_load_video_nvdec_basic(self) -> None:
        """Can stream video frames using NVDEC"""
        h264 = _get_h264_sample()

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=32,
        )

        batches = list(streamer)

        # Calculate total frames from all batches using CUDA array interface
        total_frames = sum(
            batch.__cuda_array_interface__["shape"][0] for batch in batches
        )

        # We expect 100 frames total (3 batches of 32, 32, 32, 4)
        self.assertEqual(total_frames, 100)
        self.assertEqual(len(batches), 4)  # 32, 32, 32, 4 frames

        # Check first batch
        first_batch = batches[0]
        batch_shape = first_batch.__cuda_array_interface__["shape"]
        self.assertEqual(batch_shape[0], 32)  # 32 frames in batch

        # Convert first batch to tensor to validate format
        tensor = spdl.io.to_torch(first_batch)

        # NV12 format: height = original_height + original_height // 2
        # testsrc default is 320x240, so NV12 height = 240 + 120 = 360
        # Shape is (num_frames, height, width)
        self.assertEqual(tensor.shape[0], 32)  # Number of frames
        self.assertEqual(tensor.shape[1], 360)  # Height in NV12 format
        self.assertEqual(tensor.shape[2], 320)  # Width
        self.assertEqual(tensor.dtype, torch.uint8)

    def test_streaming_load_video_nvdec_with_scaling(self) -> None:
        """Can stream video frames with scaling"""
        h264 = _get_h264_sample()

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=16,
            post_processing_params={
                "scale_width": 160,
                "scale_height": 120,
            },
        )

        batches = list(streamer)
        total_frames = sum(
            batch.__cuda_array_interface__["shape"][0] for batch in batches
        )

        self.assertEqual(total_frames, 100)

        # Check frame dimensions
        first_batch = batches[0]
        tensor = spdl.io.to_torch(first_batch)

        # NV12 format: height = scaled_height + scaled_height // 2
        # Scaled to 160x120, so NV12 height = 120 + 60 = 180
        # Shape is (num_frames, height, width)
        self.assertEqual(tensor.shape[0], 16)  # Number of frames
        self.assertEqual(tensor.shape[1], 180)  # Scaled NV12 height
        self.assertEqual(tensor.shape[2], 160)  # Scaled width

    def test_streaming_load_video_nvdec_with_cropping(self) -> None:
        """Can stream video frames with cropping"""
        h264 = _get_h264_sample()

        crop_top, crop_bottom = 40, 80
        crop_left, crop_right = 100, 50

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=25,
            post_processing_params={
                "crop_top": crop_top,
                "crop_bottom": crop_bottom,
                "crop_left": crop_left,
                "crop_right": crop_right,
            },
        )

        batches = list(streamer)
        total_frames = sum(
            batch.__cuda_array_interface__["shape"][0] for batch in batches
        )

        self.assertEqual(total_frames, 100)

        # Check cropped dimensions
        first_batch = batches[0]
        tensor = spdl.io.to_torch(first_batch)

        # Cropped dimensions: 320 - 100 - 50 = 170 width
        # 240 - 40 - 80 = 120 height
        # NV12 format: 120 + 60 = 180
        expected_width = 320 - crop_left - crop_right
        expected_height_yuv = 240 - crop_top - crop_bottom
        expected_nv12_height = expected_height_yuv + expected_height_yuv // 2

        # Shape is (num_frames, height, width)
        self.assertEqual(tensor.shape[0], 25)  # Number of frames
        self.assertEqual(tensor.shape[1], expected_nv12_height)
        self.assertEqual(tensor.shape[2], expected_width)

    def test_streaming_load_video_nvdec_small_chunks(self) -> None:
        """Can stream video with small chunk sizes"""
        h264 = _get_h264_sample()

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=5,
        )

        batches = list(streamer)
        total_frames = sum(
            batch.__cuda_array_interface__["shape"][0] for batch in batches
        )

        # 100 frames with batch size of 5 should give 20 batches
        self.assertEqual(total_frames, 100)
        self.assertEqual(len(batches), 20)

        # Each batch should have 5 frames
        for batch in batches:
            self.assertEqual(batch.__cuda_array_interface__["shape"][0], 5)

    def test_streaming_load_video_nvdec_to_rgb(self) -> None:
        """Can convert NV12 frames to RGB during streaming"""
        h264 = _get_h264_sample()

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=32,
        )

        # Get first batch and convert to RGB
        first_batch = next(iter(streamer))
        num_frames = first_batch.__cuda_array_interface__["shape"][0]
        self.assertEqual(num_frames, 32)  # 32 frames in batch

        # Convert batched NV12 to RGB
        rgb_buffer = spdl.io.nv12_to_rgb(first_batch, device_config=device_config)
        rgb_tensor = spdl.io.to_torch(rgb_buffer)

        # RGB format should be (N, 3, H, W)
        self.assertEqual(rgb_tensor.shape[0], 32)  # Number of frames
        self.assertEqual(rgb_tensor.shape[1], 3)  # RGB channels
        self.assertEqual(rgb_tensor.shape[2], 240)  # Original height
        self.assertEqual(rgb_tensor.shape[3], 320)  # Original width
        self.assertEqual(rgb_tensor.dtype, torch.uint8)

    def test_streaming_load_video_nvdec_nonexistent_file(self) -> None:
        """Should raise error for non-existent file"""
        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        with self.assertRaises(RuntimeError):
            streamer = spdl.io.streaming_load_video_nvdec(
                "nonexistent_video_file.mp4",
                device_config,
                num_frames=32,
            )
            # Try to iterate - this should fail
            next(iter(streamer))

    def test_streaming_load_video_nvdec_large_chunk_size(self) -> None:
        """Can stream when chunk size is larger than total frames"""
        h264 = _get_h264_sample()

        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            device_config,
            num_frames=200,  # More than 100 frames in video
        )

        batches = list(streamer)

        # Should get 1 batch with all 100 frames
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].__cuda_array_interface__["shape"][0], 100)

    def test_streaming_load_video_nvdec_decoder_cache(self) -> None:
        """Using cached decoder can decode frames properly"""

        # Setup: Create test video sample
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        packets = spdl.io.demux_video(h264.path)
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec, use_cache=False)
        ref = spdl.io.to_torch(decoder.decode_packets(packets.clone()))

        packets = spdl.io.demux_video(h264.path, timestamp=(1.0, 2.0))
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec, use_cache=False)
        _ = spdl.io.to_torch(decoder.decode_packets(packets.clone()))
        # implementation detail: at this point, the timestamp is stored in decoder.
        # it must be internally reset before the next decoding.

        tensors = []
        for buffer in spdl.io.streaming_load_video_nvdec(
            h264.path, cuda_config, num_frames=16
        ):
            tensors.append(spdl.io.to_torch(buffer))
        hyp = torch.cat(tensors)

        print(f"{hyp.shape=}")
        print(f"{ref.shape=}")
        torch.testing.assert_close(hyp, ref)

    def test_streaming_load_video_nvdec_after_exit_hook(self) -> None:
        """The shared decoders keep working after the exit hook (which tests
        call) shut them down."""
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        def num_frames() -> int:
            return sum(
                b.__cuda_array_interface__["shape"][0]
                for b in spdl.io.streaming_load_video_nvdec(
                    h264.path, cuda_config, num_frames=32
                )
            )

        self.assertEqual(num_frames(), 100)
        spdl.io._cuda_decoders._wait_background_shutdowns()
        self.assertEqual(num_frames(), 100)

    def test_interlaced_output_does_not_depend_on_earlier_decoding(self) -> None:
        """An interlaced clip gives the same frames whatever was decoded before
        and whatever the batch size (adaptive deinterlacing keeps history)."""
        clip = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=320x240,format=yuv420p "
            "-frames:v 40 -c:v libx264 -g 30 -bf 3 -flags +ildct+ilme sample.mp4"
        )
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        def decode(num_frames: int) -> torch.Tensor:
            return torch.cat(
                [
                    spdl.io.to_torch(b)
                    for b in spdl.io.streaming_load_video_nvdec(
                        clip.path, cuda_config, num_frames=num_frames
                    )
                ]
            )

        ref = decode(1)
        for num_frames in (1, 7, 32):
            self.assertTrue(torch.equal(decode(num_frames), ref))


# (codec, ffmpeg encoding options): clips with B-frames, so that the decoder
# holds frames back across chunks.
_EQUIVALENCE_CLIPS = [
    ("h264", "-c:v libx264 -g 30 -bf 3 sample.mp4"),
    ("hevc", "-c:v libx265 -x265-params bframes=4 sample.mp4"),
    ("vp9", "-c:v libvpx-vp9 sample.webm"),
]


def _make_clip(size: str, encode: str) -> SrcInfo:
    return get_sample(
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size},format=yuv420p "
        f"-frames:v 75 {encode}"
    )


def _legacy_batches(
    path: str,
    device_config: spdl.io.CUDAConfig,
    num_frames: int,
    **params: int,
) -> list[spdl.io.CUDABuffer]:
    """The batches of the previous implementation of
    `streaming_load_video_nvdec`, on `NvDecDecoder`."""
    demuxer = spdl.io.Demuxer(path)
    decoder = _libspdl_cuda.make_nvdec_decoder()  # type: ignore[attr-defined]
    decoder.init_decoder(device_config, demuxer.video_codec, **params)
    decoder.init_buffer(num_frames)
    ret = []
    for packets in _packet_stream(demuxer, num_frames):
        ret.extend(decoder.streaming_decode_packets(packets))
    ret.extend(decoder.flush())
    return ret


class TestStreamingLoadVideoNvdecEquivalence(unittest.TestCase):
    """`streaming_load_video_nvdec` gives the batches of `NvDecDecoder`."""

    def _check(self, path: str, num_frames: int, **params: int) -> None:
        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        ref = _legacy_batches(path, device_config, num_frames, **params)
        hyp = list(
            spdl.io.streaming_load_video_nvdec(
                path,
                device_config,
                num_frames=num_frames,
                post_processing_params=params,
            )
        )
        self.assertEqual(len(hyp), len(ref))
        for h, r in zip(hyp, ref, strict=True):
            self.assertTrue(torch.equal(spdl.io.to_torch(h), spdl.io.to_torch(r)))
            h_meta, r_meta = h.metadata, r.metadata
            assert h_meta is not None and r_meta is not None
            self.assertEqual(h_meta.pts, r_meta.pts)
            self.assertEqual(h_meta.time_base, r_meta.time_base)

    def test_codecs_and_batch_sizes(self) -> None:
        """Same batches for each codec and batch size, including batches of
        one frame and one batch larger than the clip."""
        for codec, encode in _EQUIVALENCE_CLIPS:
            clip = _make_clip("320x240", encode)
            for num_frames in (1, 7, 32, 200):
                with self.subTest(codec=codec, num_frames=num_frames):
                    self._check(clip.path, num_frames)

    def test_portrait(self) -> None:
        """Same batches for a portrait clip."""
        clip = _make_clip("240x320", _EQUIVALENCE_CLIPS[0][1])
        self._check(clip.path, 16)

    def test_crop_and_scale(self) -> None:
        """Same batches with cropping, scaling, and both."""
        clip = _make_clip("320x240", _EQUIVALENCE_CLIPS[0][1])
        crop = {"crop_left": 100, "crop_top": 40, "crop_right": 50, "crop_bottom": 80}
        scale = {"scale_width": 160, "scale_height": 120}
        for params in (crop, scale, {**crop, **scale}):
            with self.subTest(params=params):
                self._check(clip.path, 25, **params)

    def test_errors(self) -> None:
        """Invalid crop and scale raise the same errors, and a size of 0
        keeps the cropped size."""
        clip = _make_clip("320x240", _EQUIVALENCE_CLIPS[0][1])
        device_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        for params in (
            {"crop_left": -2},
            {"scale_width": 161},
            {"crop_left": 200, "crop_right": 200},
            {"crop_top": 120, "crop_bottom": 120},
        ):
            with self.subTest(params=params):
                with self.assertRaises(RuntimeError) as ref:
                    _legacy_batches(clip.path, device_config, 8, **params)
                with self.assertRaises(RuntimeError) as hyp:
                    list(
                        spdl.io.streaming_load_video_nvdec(
                            clip.path,
                            device_config,
                            num_frames=8,
                            post_processing_params=params,
                        )
                    )
                self.assertIs(type(hyp.exception), type(ref.exception))
        self._check(clip.path, 8, scale_width=0, scale_height=0)

    def test_custom_allocator(self) -> None:
        """The batches are allocated with the allocator of the config."""
        h264 = _get_h264_sample()
        allocated = []

        def allocate(size: int, device: int, stream: int) -> int:
            ptr = torch.cuda.caching_allocator_alloc(size, device, stream)
            allocated.append(ptr)
            return ptr

        device_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            allocator=(allocate, torch.cuda.caching_allocator_delete),
        )
        batches = list(
            spdl.io.streaming_load_video_nvdec(h264.path, device_config, num_frames=32)
        )
        self.assertEqual(len(batches), 4)
        self.assertEqual(
            [b.__cuda_array_interface__["data"][0] for b in batches], allocated
        )
