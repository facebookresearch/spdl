# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import gc
import threading
import unittest
from unittest.mock import MagicMock, patch

import spdl.io
import spdl.io.utils
import torch
from parameterized import parameterized

from ..fixture import FFMPEG_CLI, get_sample, load_ref_video

if not spdl.io.utils.built_with_nvcodec():
    raise unittest.SkipTest(  # pyre-ignore: [29]
        "SPDL is not compiled with NVCODEC support"
    )


DEFAULT_CUDA = 0


def _decode_video(src, timestamp=None, allocator=None, **decode_options):
    device_config = spdl.io.cuda_config(
        device_index=DEFAULT_CUDA,
        allocator=allocator,
    )
    packets = spdl.io.demux_video(src, timestamp=timestamp)
    buffer = spdl.io.decode_packets_nvdec(
        packets, device_config=device_config, **decode_options
    )
    return spdl.io.to_torch(buffer)


def _get_dummy_sample():
    cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 2 sample.mp4"
    return get_sample(cmd)


# ffmpeg lavfi commands to generate a sample for each NVDEC-supported codec.
# Default `testsrc` is 320x240 @ 25fps; `-t 2` gives the seek-window test
# room to start at t=0 with a 1-second window and still end before EOF.
# MPEG4 is intentionally absent: NVDEC's CodecID switch maps it but
# `decode_packet` raises `SPDL_FAIL("NOT IMPLEMENTED.")`
# (see fbcode/libspdl/cuda/nvdec/detail/decoder.cpp). AV1 is tested in
# `TestNvdecAv1`, because not every GPU decodes it.
_CODEC_SAMPLES = {
    "h264": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
        f"-c:v libx264 -t 2 sample.mp4"
    ),
    "hevc": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
        f"-c:v libx265 -t 2 -vtag hvc1 sample.mp4"
    ),
    "vp9": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
        f"-c:v libvpx-vp9 -t 2 sample.webm"
    ),
    "vp8": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
        f"-c:v libvpx -t 2 sample.webm"
    ),
    "mpeg2": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
        f"-c:v mpeg2video -t 2 sample.mpg"
    ),
    "mjpeg": (
        f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuvj420p "
        f"-c:v mjpeg -t 2 sample.mov"
    ),
}

# Codecs whose container FFmpeg can seek reliably. HEVC is excluded because
# of an FFmpeg upstream bug (https://trac.ffmpeg.org/ticket/9412, T240178461)
# that makes `av_seek_frame` fail / hang on HEVC streams. The HEVC row
# remains in `_CODEC_SAMPLES` so GPU-decode coverage of HEVC is preserved
# via the no-seek matrix; the seek failure is documented as a skipped test
# in fbcode/spdl/tests/io/demuxer_test.py::TestHevcSeekUpstreamBug.
_SEEKABLE_CODECS = ["h264", "vp9", "vp8", "mpeg2", "mjpeg"]


def _get_codec_sample(codec_key):
    return get_sample(_CODEC_SAMPLES[codec_key])


class TestNvdecBasic(unittest.TestCase):
    def test_nvdec_no_file(self) -> None:
        """Does not crash when handling non-existing file"""
        with self.assertRaises(RuntimeError):
            _decode_video("lcbjbbvbhiibdctiljrnfvttffictefh.mp4")

    def test_nvdec_odd_size(self) -> None:
        """Odd width/height must be rejected"""
        dummy = _get_dummy_sample()
        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, scale_width=121)

        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, scale_height=257)

    def test_nvdec_negative(self) -> None:
        """Negative options must be rejected"""
        dummy = _get_dummy_sample()
        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, crop_left=-1)

        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, crop_top=-1)

        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, crop_right=-1)

        with self.assertRaises(RuntimeError):
            _decode_video(dummy.path, crop_bottom=-1)

    def test_nvdec_after_exit_hook(self) -> None:
        """Decoding works after the exit hook (which tests call) shut the
        shared decoders down."""
        h264 = _get_h264_sample()
        num_frames = _decode_video(h264.path).shape[0]
        spdl.io._cuda_decoders._wait_background_shutdowns()
        self.assertEqual(_decode_video(h264.path).shape[0], num_frames)

    def test_nvdec_video_smoke_test(self) -> None:
        """Can decode video with NVDEC"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p -frames:v 1000 sample.mp4"

        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        print(packets)
        buffer = spdl.io.decode_packets_nvdec(
            packets,
            device_config=spdl.io.cuda_config(device_index=DEFAULT_CUDA),
        )

        tensor = spdl.io.to_torch(buffer)
        print(f"{tensor.shape=}, {tensor.dtype=}, {tensor.device=}")
        self.assertEqual(tensor.shape[0], 1000)
        self.assertEqual(tensor.shape[1], 3)
        self.assertEqual(tensor.shape[2], 240)
        self.assertEqual(tensor.shape[3], 320)


def _save(array, prefix):
    from PIL import Image

    for i, arr in enumerate(array):
        Image.fromarray(arr[0]).save(f"{prefix}_{i}.png")


def split_nv12(array):
    w = array.shape[-1]
    h0 = array.shape[-2]
    h1, h2 = h0 * 2 // 3, h0 // 3
    y = array[:, :, :h1, :]
    uv = array[:, :, h1:, :].reshape(-1, 1, h2, w // 2, 2)
    u, v = uv[..., 0], uv[..., 1]
    return y, u, v


def _get_h264_sample():
    cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p -frames:v 100 sample.mp4"
    return get_sample(cmd)


class TestNvdecCodecCoverage(unittest.TestCase):
    """GPU-decoder format coverage, split into two independent axes.

    ``test_nvdec_decode_no_seek`` runs the codec-format axis: every
    NVDEC-supported codec listed in ``_CODEC_SAMPLES`` is decoded with no
    timestamp passed to demux, so codec coverage is independent of seek
    behavior. ``test_nvdec_decode_with_seek`` runs the decode-after-seek
    axis: packets demuxed from a non-zero seek point carry pre-seek
    frames needed for reference but redundant after decode, and the GPU
    decoder must handle that.

    HEVC is omitted from the seek matrix because FFmpeg cannot seek HEVC
    upstream (https://trac.ffmpeg.org/ticket/9412, T240178461). HEVC
    GPU-decode coverage is still exercised via the no-seek row; the seek
    failure itself is documented in
    ``fbcode/spdl/tests/io/demuxer_test.py::TestHevcSeekUpstreamBug``.
    """

    @parameterized.expand(sorted(_CODEC_SAMPLES.keys()))
    def test_nvdec_decode_no_seek(self, codec_key) -> None:
        """NVDEC decodes the given codec without any demuxer seek."""
        sample = _get_codec_sample(codec_key)
        array = _decode_video(sample.path)

        self.assertEqual(array.dtype, torch.uint8)
        # testsrc default is 320x240; NVDEC outputs 3-channel by default.
        self.assertEqual(array.shape[1:], (3, 240, 320))
        self.assertGreater(array.shape[0], 0)

    @parameterized.expand(sorted(_SEEKABLE_CODECS))
    def test_nvdec_decode_with_seek(self, codec_key) -> None:
        """NVDEC decodes packets obtained from a seeked demux."""
        sample = _get_codec_sample(codec_key)
        array = _decode_video(sample.path, timestamp=(0, 1.0))

        self.assertEqual(array.dtype, torch.uint8)
        self.assertEqual(array.shape[1:], (3, 240, 320))
        self.assertGreater(array.shape[0], 0)


class TestNvdecH264(unittest.TestCase):
    def test_nvdec_decode_video_torch_allocator(self) -> None:
        """NVDEC can decode YUV420P video."""
        h264 = _get_h264_sample()
        allocator_called, deleter_called = False, False

        def allocator(size, device, stream):
            print("Calling allocator", flush=True)
            ptr = torch.cuda.caching_allocator_alloc(size, device, stream)
            nonlocal allocator_called
            allocator_called = True
            return ptr

        def deleter(ptr):
            print("Calling deleter", flush=True)
            torch.cuda.caching_allocator_delete(ptr)
            nonlocal deleter_called
            deleter_called = True

        def _test():
            self.assertFalse(allocator_called)
            self.assertFalse(deleter_called)
            array = _decode_video(
                h264.path,
                timestamp=(0, 1.0),
                allocator=(allocator, deleter),
            )
            self.assertTrue(allocator_called)
            self.assertEqual(array.dtype, torch.uint8)
            self.assertEqual(array.shape, (25, 3, 240, 320))

        _test()

        gc.collect()
        self.assertTrue(deleter_called)

    def test_nvdec_decode_h264_420p_resize(self) -> None:
        """Check NVDEC decoder with resizing."""
        h264 = _get_h264_sample()
        width, height = 160, 120

        array = _decode_video(
            h264.path,
            timestamp=(0, 1.0),
            scale_width=width,
            scale_height=height,
        )

        # _save(array, "./resize")

        self.assertEqual(array.dtype, torch.uint8)
        self.assertEqual(array.shape, (25, 3, height, width))

    def test_nvdec_decode_h264_420p_crop(self) -> None:
        """Check NVDEC decoder with cropping."""
        h264 = _get_h264_sample()
        top, bottom, left, right = 40, 80, 100, 50
        h = 240 - top - bottom
        w = 320 - left - right

        rgb = _decode_video(
            h264.path,
            timestamp=(0, 1.0),
            crop_top=top,
            crop_bottom=bottom,
            crop_left=left,
            crop_right=right,
        )

        self.assertEqual(rgb.dtype, torch.uint8)
        self.assertEqual(rgb.shape, (25, 3, h, w))

        rgba0 = _decode_video(
            h264.path,
            timestamp=(0, 1.0),
        )

        for i in range(3):
            torch.testing.assert_close(
                rgb[:, i], rgba0[:, i, top : top + h, left : left + w]
            )

    def test_nvdec_decode_crop_resize(self) -> None:
        """Check NVDEC decoder with cropping and resizing."""
        h264 = _get_h264_sample()
        top, bottom, left, right = 40, 80, 100, 60
        h = (240 - top - bottom) // 2
        w = (320 - left - right) // 2

        array = _decode_video(
            h264.path,
            timestamp=(0.0, 1.0),
            crop_top=top,
            crop_bottom=bottom,
            crop_left=left,
            crop_right=right,
            scale_width=w,
            scale_height=h,
        )

        self.assertEqual(array.dtype, torch.uint8)
        self.assertEqual(array.shape, (25, 3, h, w))


def _is_ffmpeg4():
    vers = spdl.io.utils.get_ffmpeg_versions()
    print(vers)
    return vers["libavutil"][0] < 57


class TestNvdecStateIsolation(unittest.TestCase):
    def test_decoder_state_isolation_crop_resize(self) -> None:
        """Test that decoder state is properly reset between uses.

        This test verifies that crop/resize parameters from one decoding
        operation don't leak into subsequent operations when using the
        cached thread-local decoder.

        Without proper reset(), running a decode with crop+resize followed
        by a decode with only crop would incorrectly apply the previous
        resize parameters.

        See https://github.com/facebookresearch/spdl/issues/1159
        """
        h264 = _get_h264_sample()

        # First decode: crop + resize
        top1, bottom1, left1, right1 = 40, 80, 100, 60
        h1 = (240 - top1 - bottom1) // 2
        w1 = (320 - left1 - right1) // 2

        array1 = _decode_video(
            h264.path,
            timestamp=(0.0, 1.0),
            crop_top=top1,
            crop_bottom=bottom1,
            crop_left=left1,
            crop_right=right1,
            width=w1,
            height=h1,
        )

        self.assertEqual(array1.shape, (25, 3, h1, w1))

        # Second decode: only crop (no resize)
        # This should NOT be affected by the previous resize parameters
        top2, bottom2, left2, right2 = 40, 80, 100, 50
        h2 = 240 - top2 - bottom2
        w2 = 320 - left2 - right2

        array2 = _decode_video(
            h264.path,
            timestamp=(0.0, 1.0),
            crop_top=top2,
            crop_bottom=bottom2,
            crop_left=left2,
            crop_right=right2,
        )

        # Verify the second decode has the correct dimensions
        # (not affected by the first decode's resize)
        self.assertEqual(
            array2.shape,
            (25, 3, h2, w2),
            f"Expected shape (25, 3, {h2}, {w2}) but got {array2.shape}. "
            "This indicates state leakage from previous decode operation.",
        )

        # Also verify against a reference decode with the same crop parameters
        array_ref = _decode_video(
            h264.path,
            timestamp=(0.0, 1.0),
        )

        for i in range(3):
            torch.testing.assert_close(
                array2[:, i],
                array_ref[:, i, top2 : top2 + h2, left2 : left2 + w2],
                msg=f"Channel {i} content mismatch. "
                "This indicates incorrect crop/resize was applied.",
            )


class TestColorConversion(unittest.TestCase):
    @unittest.skipIf(_is_ffmpeg4(), "FFmpeg4 is known to return a different result.")
    def test_color_conversion_rgb(self) -> None:
        """Pure red, green and blue come back as (N,3,H,W) RGB within
        rounding."""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y                    \
            -f lavfi -i color=color=0xff0000:size=32x64 \
            -f lavfi -i color=color=0x00ff00:size=32x64 \
            -f lavfi -i color=color=0x0000ff:size=32x64 \
            -filter_complex hstack=inputs=3             \
            -frames:v 25 sample.mp4
        """
        height, width = 64, 32
        sample = get_sample(cmd)

        array = _decode_video(sample.path, pix_fmt="rgb")

        self.assertEqual(array.dtype, torch.uint8)
        self.assertEqual(array.shape, (25, 3, height, 3 * width))

        # The video is untagged, so it is converted back with the matrix that
        # encoded it (BT.601), and the colors come back within rounding.
        for i, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
            region = array[:, :, :, i * width : (i + 1) * width].cpu().to(torch.int16)
            expected = torch.tensor(color, dtype=torch.int16).view(1, 3, 1, 1)
            self.assertLessEqual(int((region - expected).abs().max()), 3)


def _create_mock_decoder() -> MagicMock:
    """Create a mock decoder with init and _reset methods."""
    mock_decoder = MagicMock()
    mock_decoder.init = MagicMock()
    mock_decoder._reset = MagicMock()
    return mock_decoder


def _get_test_data() -> tuple:
    """Get common test data: packets and cuda_config."""
    h264 = _get_h264_sample()
    packets = spdl.io.demux_video(h264.path)
    cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    return packets, cuda_config


class TestNvdecThreadLocalCaching(unittest.TestCase):
    """Test the thread-local caching mechanism for NVDEC decoders."""

    def setUp(self) -> None:
        """Set up mocks for decoder creation."""
        # Clean up any cached decoders before each test
        spdl.io._core._del_cached_decoder()

    def tearDown(self) -> None:
        """Clean up after each test."""
        # Clean up any cached decoders after each test
        spdl.io._core._del_cached_decoder()

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_decoder_caching_same_thread(self, mock_nvdec_decoder: MagicMock) -> None:
        """Verify that nvdec_decoder returns the same cached instance within the same thread."""
        # Setup: Mock decoder creation to return a mock object
        mock_nvdec_decoder.return_value = _create_mock_decoder()
        packets, cuda_config = _get_test_data()

        # Execute: Create two decoders with use_cache=True
        decoder1 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)
        decoder2 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)

        # Assert: Both references should point to the same cached instance
        self.assertIs(
            decoder1, decoder2, "Decoders should be the same instance when cached"
        )
        # Verify decoder was created only once
        self.assertEqual(
            mock_nvdec_decoder.call_count, 1, "Decoder should be created only once"
        )

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_decoder_no_caching(self, mock_nvdec_decoder: MagicMock) -> None:
        """Verify that nvdec_decoder creates a new instance when use_cache=False."""
        # Setup: Mock decoder creation to return different mock objects each time
        mock_nvdec_decoder.side_effect = [
            _create_mock_decoder(),
            _create_mock_decoder(),
        ]
        packets, cuda_config = _get_test_data()

        # Execute: Create two decoders with use_cache=False
        decoder1 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=False)
        decoder2 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=False)

        # Assert: References should be different instances
        self.assertIsNot(
            decoder1, decoder2, "Decoders should be different instances when not cached"
        )
        # Verify decoder was created twice
        self.assertEqual(
            mock_nvdec_decoder.call_count, 2, "Decoder should be created twice"
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cached_decoder_refreshes_cuda_config(self) -> None:
        """A cached decoder uses the latest allocator and CUDA stream."""
        sample = _get_h264_sample()
        packets = spdl.io.demux_video(sample.path)
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        self.assertIsNotNone(codec)
        assert codec is not None

        first_allocations: list[tuple[int, int]] = []
        second_allocations: list[tuple[int, int]] = []

        def make_allocator(allocations):
            def allocate(size, device, stream):
                allocations.append((device, stream))
                return torch.cuda.caching_allocator_alloc(size, device, stream)

            return allocate, torch.cuda.caching_allocator_delete

        first_stream = torch.cuda.Stream(device=DEFAULT_CUDA)
        second_stream = torch.cuda.Stream(device=DEFAULT_CUDA)
        first_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            stream=first_stream.cuda_stream,
            allocator=make_allocator(first_allocations),
        )
        second_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            stream=second_stream.cuda_stream,
            allocator=make_allocator(second_allocations),
        )

        decoder = spdl.io.nvdec_decoder(first_config, codec, use_cache=True)
        try:
            first_buffer = decoder.decode_packets(packets.clone())
            cached_decoder = spdl.io.nvdec_decoder(second_config, codec, use_cache=True)
            second_buffer = cached_decoder.decode_packets(packets.clone())
        except RuntimeError as error:
            if "CUDA_ERROR_NO_DEVICE" in str(error):
                self.skipTest("NVDEC device is not available")
            raise

        self.assertIs(cached_decoder, decoder)
        self.assertGreater(len(first_allocations), 0)
        self.assertGreater(len(second_allocations), 0)
        for _, stream in first_allocations:
            self.assertEqual(stream, first_stream.cuda_stream)
        for _, stream in second_allocations:
            self.assertEqual(stream, second_stream.cuda_stream)
        del first_buffer, second_buffer

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_decoder_caching_different_threads(
        self, mock_nvdec_decoder: MagicMock
    ) -> None:
        """Verify that different threads get different decoder instances even when `use_cache=True`."""
        # Setup: Mock decoder creation to track creation count
        creation_count = {"count": 0}
        creation_lock = threading.Lock()

        def create_mock_decoder_with_count():
            with creation_lock:
                creation_count["count"] += 1
            return _create_mock_decoder()

        mock_nvdec_decoder.side_effect = create_mock_decoder_with_count
        packets, cuda_config = _get_test_data()

        decoder_refs = []

        def get_decoder_in_thread():
            decoder = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)
            decoder_refs.append(id(decoder))

        # Execute: Create decoders in two different threads
        thread1 = threading.Thread(target=get_decoder_in_thread)
        thread2 = threading.Thread(target=get_decoder_in_thread)

        thread1.start()
        thread2.start()
        thread1.join()
        thread2.join()

        # Assert: Different threads should get different decoder instances
        self.assertEqual(
            len(decoder_refs), 2, "Should have captured two decoder references"
        )
        self.assertNotEqual(
            decoder_refs[0],
            decoder_refs[1],
            "Different threads should have different decoder instances",
        )
        # Verify decoder was created twice (once per thread)
        self.assertEqual(
            creation_count["count"], 2, "Decoder should be created once per thread"
        )

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_decoder_cache_cleared_on_crop(self, mock_nvdec_decoder: MagicMock) -> None:
        """Verify that providing crop parameters forces recreation of the decoder.

        # Note this is not a spec. It's just the way the implementation is.
        # We prefer to keep cache even when cropping is provided, but we have not figured
        # out the way yet.
        # Feel free to delete this test if you figured.
        """

        # Setup: Mock decoder creation to return different mock objects each time
        mock_nvdec_decoder.side_effect = [
            _create_mock_decoder(),
            _create_mock_decoder(),
        ]
        packets, cuda_config = _get_test_data()

        # Execute: Create a decoder without crop, then with crop (use_cache is True but should be ignored)
        decoder1 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)
        decoder2 = spdl.io.nvdec_decoder(  # noqa: F841
            cuda_config,
            packets.codec,
            use_cache=True,
            crop_left=10,
        )

        # Assert: Should be different instances because crop forces recreation
        self.assertIsNot(
            decoder1, decoder2, "Crop parameters should force decoder recreation"
        )
        # Verify decoder was created twice (crop forces recreation)
        self.assertEqual(
            mock_nvdec_decoder.call_count,
            2,
            "Decoder should be recreated when crop parameters change",
        )

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_cache_cleanup_with_hasattr_delattr(
        self, mock_nvdec_decoder: MagicMock
    ) -> None:
        """Verify that cache cleanup works correctly with hasattr/delattr pattern."""
        # Setup: Mock decoder creation
        mock_nvdec_decoder.return_value = _create_mock_decoder()
        packets, cuda_config = _get_test_data()

        # Execute: Create decoder, delete cache, create again
        decoder1 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)  # noqa: F841
        spdl.io._core._del_cached_decoder()
        decoder2 = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=True)  # noqa: F841

        # Assert: Second decoder should be a different instance after cache clear
        # Note: Due to mocking, they'll have the same mock object, but verify creation count
        self.assertEqual(
            mock_nvdec_decoder.call_count,
            2,
            "Decoder should be created twice after cache clear",
        )

    @patch("spdl.io._core._nvdec_decoder.NvDecDecoder")
    def test_thread_local_isolation_with_getattr(
        self, mock_nvdec_decoder: MagicMock
    ) -> None:
        """Verify getattr properly handles thread-local storage without AttributeError."""
        # Setup: Mock decoder creation to return unique mocks
        mock_nvdec_decoder.side_effect = lambda: _create_mock_decoder()
        packets, cuda_config = _get_test_data()

        results = []
        errors = []

        def get_decoder_in_thread() -> None:
            try:
                # This tests that getattr() works correctly even when _decoder doesn't exist yet
                decoder = spdl.io.nvdec_decoder(
                    cuda_config, packets.codec, use_cache=True
                )
                results.append(decoder)
            except AttributeError as e:
                errors.append(f"AttributeError: {e}")
            except Exception as e:
                errors.append(f"Unexpected error: {e}")

        # Execute: Create decoders in multiple threads to test getattr behavior
        threads = [threading.Thread(target=get_decoder_in_thread) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # Assert: All threads should complete without AttributeError
        self.assertEqual(
            len(errors),
            0,
            f"getattr() should handle missing _decoder attribute gracefully: {errors}",
        )
        self.assertEqual(len(results), 3, "All threads should create decoders")
        # Verify each thread got its own decoder instance
        self.assertEqual(
            len({id(d) for d in results}),
            3,
            "Each thread should have a unique decoder instance",
        )


class TestDecodePackets(unittest.TestCase):
    """Tests for the decode_packets method (batch decoding with pre-allocated buffers)."""

    def test_decode_packets_outputs_expected_data(self) -> None:
        """Verify decode_packets outputs data with expected shape and dtype."""
        # Setup: Create test video sample
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        packets = spdl.io.demux_video(h264.path, timestamp=(0, 1.0))

        # Apply BSF for H264
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets

        # Execute: Use nvdec_decoder with decode_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec)
        buffers = decoder.decode_packets(packets)

        # Convert to torch tensor to verify shape and dtype
        tensor = spdl.io.to_torch(buffers)

        # Assert: Verify expected data format
        # decode_packets returns NV12 buffer with shape [num_frames, h*1.5, width]
        # For testsrc default 320x240: h*1.5 = 360
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(len(tensor.shape), 3)  # [num_frames, h*1.5, width]
        self.assertEqual(tensor.shape[0], 25)  # 25 frames for 1 second at 25fps
        self.assertEqual(tensor.shape[1], 360)  # 240 * 1.5 = 360 (NV12 height)
        self.assertEqual(tensor.shape[2], 320)  # testsrc default width

    def test_decode_packets_matches_streaming_decode(self) -> None:
        """Verify decode_packets produces the same result as streaming_load_video_nvdec."""
        # Setup: Create test video sample
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        # Execute: Decode using decode_packets (batch decode)
        packets = spdl.io.demux_video(h264.path)
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec, use_cache=False)
        batch_buffer = decoder.decode_packets(packets)

        # Execute: Decode using streaming_load_video_nvdec (streaming decode)
        # Use a large batch size to get all frames in one batch
        streamer = spdl.io.streaming_load_video_nvdec(
            h264.path,
            cuda_config,
            num_frames=100,  # Large enough for all frames
        )
        streaming_batches = list(streamer)

        # Convert both to tensors for comparison
        batch_tensor = spdl.io.to_torch(batch_buffer)
        streaming_tensor = spdl.io.to_torch(streaming_batches[0])

        # Assert: Both methods should produce identical NV12 results
        self.assertEqual(batch_tensor.shape, streaming_tensor.shape)
        self.assertEqual(batch_tensor.dtype, streaming_tensor.dtype)

        # Compare actual pixel values
        torch.testing.assert_close(batch_tensor, streaming_tensor)

    def test_decoder_cache(self) -> None:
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

        # decode with timestamp.
        packets = spdl.io.demux_video(h264.path, timestamp=(1.0, 2.0))
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec, use_cache=True)
        _ = decoder.decode_packets(packets)
        # implementation detail: at this point, the timestamp is stored in decoder.
        # it must be internally reset before the next decoding.

        packets = spdl.io.demux_video(h264.path)
        filtered_packets = spdl.io.apply_bsf(packets, "h264_mp4toannexb")
        assert filtered_packets is not None
        packets = filtered_packets
        codec = packets.codec
        assert codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, codec, use_cache=True)
        hyp = spdl.io.to_torch(decoder.decode_packets(packets.clone()))

        torch.testing.assert_close(hyp, ref)


class TestDecodePacketsNvdecOutput(unittest.TestCase):
    """Tests for the RGB/BGR output of decode_packets_nvdec."""

    @parameterized.expand([("rgb",), ("bgr",)])
    def test_matches_nv12_conversion(self, pix_fmt: str) -> None:
        """RGB/BGR output equals the NV12 output converted with nv12_to_rgb/bgr."""
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        packets = spdl.io.demux_video(h264.path)
        annexb = spdl.io.apply_bsf(packets.clone(), "h264_mp4toannexb")
        assert annexb is not None and annexb.codec is not None
        decoder = spdl.io.nvdec_decoder(cuda_config, annexb.codec, use_cache=False)
        nv12 = decoder.decode_packets(annexb)
        convert = spdl.io.nv12_to_rgb if pix_fmt == "rgb" else spdl.io.nv12_to_bgr
        ref = spdl.io.to_torch(convert(nv12, device_config=cuda_config, sync=True))

        hyp = spdl.io.to_torch(
            spdl.io.decode_packets_nvdec(
                packets,
                device_config=cuda_config,
                pix_fmt=pix_fmt,
                color_matrix="bt709",
                color_range="limited",
            )
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_allocates_frames_in_window_only(self) -> None:
        """The output is the only allocation, sized for the frames in the window."""
        h264 = _get_h264_sample()
        # The packets start from the key frame at 0, before the window.
        packets = spdl.io.demux_video(h264.path, timestamp=(1.0, 2.0))
        sizes: list[int] = []

        def allocate(size: int, device: int, stream: int) -> int:
            sizes.append(size)
            return torch.cuda.caching_allocator_alloc(size, device, stream)

        cuda_config = spdl.io.cuda_config(
            device_index=DEFAULT_CUDA,
            allocator=(allocate, torch.cuda.caching_allocator_delete),
        )

        tensor = spdl.io.to_torch(
            spdl.io.decode_packets_nvdec(packets, device_config=cuda_config)
        )

        self.assertEqual(tensor.shape, (25, 3, 240, 320))
        self.assertEqual(sizes, [tensor.numel()])


class TestNvdecDecoderReuse(unittest.TestCase):
    """The cached decoder handles changes of codec and resolution between clips."""

    def setUp(self) -> None:
        spdl.io._core._del_cached_decoder()

    def tearDown(self) -> None:
        spdl.io._core._del_cached_decoder()

    def test_codec_and_resolution_changes(self) -> None:
        """Decoding a mix of codecs and sizes with the cached decoder matches fresh decoders."""
        srcs = [
            get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size={size},format=yuv420p "
                f"-c:v {encoder} -t 1 sample.mp4"
            )
            for encoder, size in [
                ("libx264", "320x240"),
                ("libx265", "320x240"),
                ("libx264", "640x480"),
                ("libx265", "480x272"),
            ]
        ]
        order = [0, 1, 2, 3, 0, 2, 1, 3]
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        def decode(i: int) -> torch.Tensor:
            packets = spdl.io.demux_video(srcs[i].path)
            buffer = spdl.io.decode_packets_nvdec(packets, device_config=cuda_config)
            return spdl.io.to_torch(buffer).clone()

        refs = []
        for i in order:
            spdl.io._core._del_cached_decoder()
            refs.append(decode(i))
        spdl.io._core._del_cached_decoder()
        hyps = [decode(i) for i in order]
        torch.cuda.synchronize()

        for hyp, ref in zip(hyps, refs, strict=True):
            torch.testing.assert_close(hyp, ref, rtol=0, atol=0)

    def test_decoding_error_keeps_decoder_usable(self) -> None:
        """After a stream fails to decode, the cached decoder decodes the next ones correctly."""
        # 4:4:4 is not decoded into NV12, so decoding it fails inside the parser.
        bad = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv444p "
            "-c:v libx265 -t 1 sample.mp4"
        )
        goods = [
            get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
                f"-c:v {encoder} -t 1 sample.mp4"
            )
            for encoder in ["libx265", "libx264"]
        ]
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)

        def decode(path: str) -> torch.Tensor:
            packets = spdl.io.demux_video(path)
            buffer = spdl.io.decode_packets_nvdec(packets, device_config=cuda_config)
            return spdl.io.to_torch(buffer).clone()

        refs = []
        for good in goods:
            spdl.io._core._del_cached_decoder()
            refs.append(decode(good.path))
        spdl.io._core._del_cached_decoder()
        decode(goods[0].path)
        with self.assertRaises(RuntimeError):
            decode(bad.path)
        hyps = [decode(good.path) for good in goods]
        torch.cuda.synchronize()

        for hyp, ref in zip(hyps, refs, strict=True):
            torch.testing.assert_close(hyp, ref, rtol=0, atol=0)


class TestNvdecAv1(unittest.TestCase):
    def test_av1_matches_software_decode(self) -> None:
        """NVDEC decodes AV1 into the same NV12 frames as FFmpeg's software decoder."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
            "-c:v libaom-av1 -cpu-used 8 -t 1 sample.mp4"
        )
        packets = spdl.io.demux_video(sample.path)
        assert packets.codec is not None
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        decoder = spdl.io.nvdec_decoder(cuda_config, packets.codec, use_cache=False)
        try:
            buffer = decoder.decode_packets(packets)
        except RuntimeError as e:
            if "not supported on this GPU" in str(e):
                self.skipTest("This GPU does not decode AV1.")
            raise
        hyp = spdl.io.to_torch(buffer).cpu()

        ref = load_ref_video(
            sample.path, (-1, 360, 320), filter_desc="format=pix_fmts=nv12"
        )
        torch.testing.assert_close(hyp, torch.from_numpy(ref), rtol=0, atol=0)


class TestNvdecHighBitDepth(unittest.TestCase):
    def test_hevc_10bit_decodes_to_nv12(self) -> None:
        """10-bit HEVC is decoded into 8-bit NV12 close to FFmpeg's conversion."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p10le "
            "-c:v libx265 -t 1 sample.mp4"
        )
        packets = spdl.io.demux_video(sample.path)
        annexb = spdl.io.apply_bsf(packets, "hevc_mp4toannexb")
        assert annexb is not None and annexb.codec is not None
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        decoder = spdl.io.nvdec_decoder(cuda_config, annexb.codec, use_cache=False)

        hyp = spdl.io.to_torch(decoder.decode_packets(annexb)).cpu()

        ref = torch.from_numpy(
            load_ref_video(
                sample.path, (-1, 360, 320), filter_desc="format=pix_fmts=nv12"
            )
        )
        self.assertEqual(hyp.shape, ref.shape)
        self.assertLess((hyp.float() - ref.float()).abs().mean().item(), 1.0)


def _cpu_rgb(
    packets: spdl.io.VideoPackets,
    pix_fmt: str,
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int = 0,
    crop_bottom: int = 0,
) -> torch.Tensor:
    """FFmpeg's CPU decoding to NV12 (exact for 8-bit H.264, HEVC and VP9),
    cropped and converted with `nv12_to_rgb` or `nv12_to_bgr`."""
    frames = spdl.io.decode_packets(packets, filter_desc="format=nv12")
    nv12 = spdl.io.to_torch(spdl.io.convert_frames(frames))
    nv12 = nv12.reshape(nv12.shape[0], -1, nv12.shape[-1])
    h, w = nv12.shape[1] * 2 // 3, nv12.shape[2]
    y = nv12[:, crop_top : h - crop_bottom, crop_left : w - crop_right]
    uv = nv12[
        :, h + crop_top // 2 : h + (h - crop_bottom) // 2, crop_left : w - crop_right
    ]
    cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
    nv12 = spdl.io.transfer_buffer(
        torch.cat([y, uv], dim=1).contiguous().numpy(), device_config=cuda_config
    )
    convert = spdl.io.nv12_to_rgb if pix_fmt == "rgb" else spdl.io.nv12_to_bgr
    return spdl.io.to_torch(convert(nv12, device_config=cuda_config, sync=True)).cpu()


class TestDecodePacketsNvdecReference(unittest.TestCase):
    """`decode_packets_nvdec` against FFmpeg's decoding on the CPU."""

    def _check(
        self,
        src: str,
        pix_fmt: str = "rgb",
        window: tuple[float, float] | None = None,
        **crop: int,
    ) -> None:
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        hyp = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(src, timestamp=window),
            device_config=cuda_config,
            pix_fmt=pix_fmt,
            crop_left=crop.get("crop_left", 0),
            crop_top=crop.get("crop_top", 0),
            crop_right=crop.get("crop_right", 0),
            crop_bottom=crop.get("crop_bottom", 0),
            # The conversion of `nv12_to_rgb` (see `_cpu_rgb`).
            color_matrix="bt709",
            color_range="limited",
        )
        ref = _cpu_rgb(spdl.io.demux_video(src, timestamp=window), pix_fmt, **crop)
        torch.testing.assert_close(spdl.io.to_torch(hyp).cpu(), ref, rtol=0, atol=0)
        meta = hyp.metadata
        assert meta is not None
        self.assertEqual(len(meta.timestamps), ref.shape[0])
        self.assertEqual(meta.timestamps, sorted(meta.timestamps))
        if window is None:
            expected = sorted(spdl.io.demux_video(src).get_timestamps())
            torch.testing.assert_close(meta.timestamps, expected)
        else:
            self.assertTrue(all(window[0] <= t <= window[1] for t in meta.timestamps))

    def test_codecs(self) -> None:
        """The frames and timestamps of the CPU decoding, for H.264 and HEVC
        with B-frames and VP9, in RGB and BGR."""
        for encode in (
            "-c:v libx264 -g 30 -bf 3 sample.mp4",
            "-c:v libx265 -x265-params bframes=4 sample.mp4",
            "-c:v libvpx-vp9 sample.webm",
        ):
            src = get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc,format=yuv420p "
                f"-frames:v 50 {encode}"
            )
            for pix_fmt in ("rgb", "bgr"):
                with self.subTest(encode=encode, pix_fmt=pix_fmt):
                    self._check(src.path, pix_fmt)

    def test_window_and_crop(self) -> None:
        """The frames of a time window, and cropped frames."""
        h264 = _get_h264_sample()
        self._check(h264.path, window=(1.0, 2.0))
        self._check(
            h264.path, crop_left=100, crop_top=40, crop_right=50, crop_bottom=80
        )

    def test_scale(self) -> None:
        """Scaled frames are those of `CudaDecoders`, and a size of 0 keeps
        the cropped size."""
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        hyp = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(h264.path),
            device_config=cuda_config,
            scale_width=160,
            scale_height=120,
        )
        with spdl.io.cuda_decoders(cuda_config) as decoders:
            ref = decoders.decode(
                spdl.io.demux_video(h264.path, bsf="h264_mp4toannexb"),
                pix_fmt="rgb",
                scale_width=160,
                scale_height=120,
            )
        torch.testing.assert_close(
            spdl.io.to_torch(hyp).cpu(), spdl.io.to_torch(ref).cpu(), rtol=0, atol=0
        )
        same = spdl.io.decode_packets_nvdec(
            spdl.io.demux_video(h264.path),
            device_config=cuda_config,
            scale_width=0,
            scale_height=0,
        )
        self.assertEqual(spdl.io.to_torch(same).shape[1:], (3, 240, 320))

    def test_errors(self) -> None:
        """Invalid crop and scale raise `RuntimeError`."""
        h264 = _get_h264_sample()
        cuda_config = spdl.io.cuda_config(device_index=DEFAULT_CUDA)
        for left, right, width in ((-2, 0, -1), (0, 0, 161), (200, 200, -1)):
            with self.subTest(left=left, right=right, width=width):
                with self.assertRaises(RuntimeError):
                    spdl.io.decode_packets_nvdec(
                        spdl.io.demux_video(h264.path),
                        device_config=cuda_config,
                        crop_left=left,
                        crop_right=right,
                        scale_width=width,
                    )
