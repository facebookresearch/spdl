# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import gc
import time
import unittest
import warnings
from collections.abc import Callable, Sequence
from unittest import mock

import numpy as np
import spdl.io
from parameterized import parameterized
from spdl.io import _composite, _core

from ..fixture import assert_rgb_close, FFMPEG_CLI, get_sample

CMDS = {
    "audio": f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=frequency=1000:sample_rate=48000:duration=3 -c:a pcm_s16le sample.wav",
    "video": f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 25 sample.mp4",
    "image": f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i color=0x000000,format=gray -frames:v 1 sample.png",
}


class TestDemuxWithCodec(unittest.TestCase):
    @parameterized.expand(
        [
            ("audio",),
            ("video",),
            ("image",),
        ]
    )
    def test_demux_with_codec(self, media_type: str) -> None:
        """When using demux_audio/video/image, the resulting packets contain codec"""

        cmd = CMDS[media_type]

        sample = get_sample(cmd)

        demux_method = getattr(spdl.io, f"demux_{media_type}")
        packets = demux_method(sample.path)
        codec = packets.codec
        self.assertIsNotNone(codec)
        self.assertIsNotNone(codec.name)

        if media_type == "video":
            packets = spdl.io.apply_bsf(packets, "null")

            codec = packets.codec
            self.assertIsNotNone(codec)
            self.assertIsNotNone(codec.name)


class TestDemuxWithoutCodec(unittest.TestCase):
    def test_demux_without_codec(self) -> None:
        """When using streaming_demux, the resulting packets does not contain codec"""

        cmd = f'{FFMPEG_CLI} -lavfi "testsrc;sine" -t 10 out.mp4'

        sample = get_sample(cmd)

        demuxer = spdl.io.Demuxer(sample.path)
        v_bsf = spdl.io.BSF(demuxer.video_codec, "null")
        a_bsf = spdl.io.BSF(demuxer.audio_codec, "null")
        num_packets = 0
        for packets in demuxer.streaming_demux(num_packets=5):
            filtered: spdl.io.AudioPackets | spdl.io.VideoPackets | None
            num_packets += 1
            codec = packets.codec
            self.assertIsNone(codec)

            if isinstance(packets, spdl.io.AudioPackets):
                filtered = a_bsf.filter(packets)
            elif isinstance(packets, spdl.io.VideoPackets):
                filtered = v_bsf.filter(packets)
            else:
                raise RuntimeError("Unexpected packet type")

            assert filtered is not None
            codec = filtered.codec
            self.assertIsNone(codec)
        self.assertGreater(num_packets, 10)


class TestBSFTimeBase(unittest.TestCase):
    def test_demux_with_bsf_keeps_time_base(self) -> None:
        """Packets demuxed through a bitstream filter keep the stream's time
        base, so their timestamps and time window can be used."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -t 2 "
            "-c:v libx264 sample.mp4"
        )
        sample = get_sample(cmd)
        ref = spdl.io.demux_video(sample.path, timestamp=(0.5, 1.0))
        packets = spdl.io.demux_video(
            sample.path, timestamp=(0.5, 1.0), bsf="h264_mp4toannexb"
        )
        assert packets.codec is not None and ref.codec is not None
        self.assertEqual(packets.codec.time_base, ref.codec.time_base)
        self.assertEqual(packets.get_timestamps(), ref.get_timestamps())
        frames = spdl.io.decode_packets(packets)
        self.assertEqual(len(frames), len(spdl.io.decode_packets(ref)))


def _load_from_packets(packets):
    frames = spdl.io.decode_packets(packets)
    buffer = spdl.io.convert_frames(frames)
    return spdl.io.to_numpy(buffer)


class TestAudioPacketsAttributes(unittest.TestCase):
    def test_audio_packets_attributes(self) -> None:
        """AudioPackets have sample_rate and num_channels attributes"""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i sine=sample_rate=8000:frequency=305:duration=5 \
        -f lavfi -i sine=sample_rate=8000:frequency=300:duration=5 \
        -filter_complex amerge  -c:a pcm_s16le sample.wav
        """
        # fmt: on
        sample = get_sample(cmd)

        packets = spdl.io.demux_audio(sample.path)
        self.assertEqual(packets.sample_rate, 8000)
        self.assertEqual(packets.num_channels, 2)


class TestVideoPacketsAttributes(unittest.TestCase):
    @parameterized.expand(
        [
            ((30, 1),),
            ((60, 1),),
            ((120, 1),),
            ((30000, 1001),),
        ]
    )
    def test_video_packets_attributes(self, rate: tuple[int, int]) -> None:
        """VideoPackets have width, height, pixe_format attributes"""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -r {rate[0]}/{rate[1]} -i testsrc -frames:v 25 sample.mp4"
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        self.assertEqual(packets.width, 320)
        self.assertEqual(packets.height, 240)
        self.assertEqual(packets.pix_fmt, "yuv444p")
        self.assertEqual(packets.frame_rate, rate)


class TestImagePacketsAttributes(unittest.TestCase):
    def test_image_packets_attributes(self) -> None:
        """ImagePackets have width, height, pixe_format attributes"""
        cmd = CMDS["image"]
        sample = get_sample(cmd)

        packets = spdl.io.demux_image(sample.path)
        self.assertEqual(packets.width, 320)
        self.assertEqual(packets.height, 240)
        self.assertEqual(packets.pix_fmt, "gray")


class TestClonePackets(unittest.TestCase):
    @parameterized.expand(
        [
            ("audio",),
            ("video",),
            ("image",),
        ]
    )
    def test_clone_packets(self, media_type: str) -> None:
        """Cloning packets allows to decode twice"""
        cmd = CMDS[media_type]
        sample = get_sample(cmd)

        demux_funcs: dict[
            str,
            Callable[
                [str],
                spdl.io.AudioPackets | spdl.io.VideoPackets | spdl.io.ImagePackets,
            ],
        ] = {
            "audio": spdl.io.demux_audio,
            "video": spdl.io.demux_video,
            "image": spdl.io.demux_image,
        }
        demux_func = demux_funcs[media_type]

        packets1 = demux_func(sample.path)
        packets2 = packets1.clone()

        array1 = _load_from_packets(packets1)
        array2 = _load_from_packets(packets2)

        np.testing.assert_array_equal(array1, array2, strict=True)

    @parameterized.expand(
        [
            ("audio",),
            ("video",),
            ("image",),
        ]
    )
    def test_clone_invalid_packets(self, media_type: str) -> None:
        """Attempt to clone already released packet raises RuntimeError instead of segfault"""
        cmd = CMDS[media_type]
        sample = get_sample(cmd)

        packets: spdl.io.AudioPackets | spdl.io.VideoPackets | spdl.io.ImagePackets
        if media_type == "audio":
            packets = spdl.io.demux_audio(sample.path)
            _ = spdl.io.decode_packets(packets)
        elif media_type == "video":
            packets = spdl.io.demux_video(sample.path)
            _ = spdl.io.decode_packets(packets)
        elif media_type == "image":
            packets = spdl.io.demux_image(sample.path)
            _ = spdl.io.decode_packets(packets)
        else:
            raise RuntimeError("Unexpected media type")

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="nanobind: attempted to access a relinquished instance.*",
                category=RuntimeWarning,
            )
            with self.assertRaises(TypeError):
                packets.clone()

    @parameterized.expand(
        [
            ("audio",),
            ("video",),
            ("image",),
        ]
    )
    def test_clone_packets_multi(self, media_type: str) -> None:
        """Can clone multiple times"""
        cmd = CMDS[media_type]
        sample = get_sample(cmd)
        N = 100

        demux_funcs: dict[
            str,
            Callable[
                [str],
                spdl.io.AudioPackets | spdl.io.VideoPackets | spdl.io.ImagePackets,
            ],
        ] = {
            "audio": spdl.io.demux_audio,
            "video": spdl.io.demux_video,
            "image": spdl.io.demux_image,
        }
        demux_func = demux_funcs[media_type]

        packets = demux_func(sample.path)
        clones = [packets.clone() for _ in range(N)]

        array = _load_from_packets(packets)
        arrays = [_load_from_packets(c) for c in clones]

        for i in range(N):
            np.testing.assert_array_equal(array, arrays[i], strict=True)


class TestSampleDecodingTime(unittest.TestCase):
    def test_sample_decoding_time(self) -> None:
        """Sample decoding works"""
        # https://stackoverflow.com/questions/63725248/how-can-i-set-gop-size-to-be-a-multiple-of-the-input-framerate
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc "
            '-force_key_frames "expr:eq(mod(n, 25), 0)" '
            "-frames:v 5000 sample.mp4"
        )
        # Note: You can use the following command to check that the generated video has the keyframes
        # at the expected positions:
        # Ref: https://www.reddit.com/r/ffmpeg/comments/k6su5f/how_can_i_get_an_output_of_all_keyframe/
        # Use ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__
        sample = get_sample(cmd)

        indices = list(range(0, 5000, 100))

        packets = spdl.io.demux_video(sample.path)
        t0 = time.monotonic()
        frames: spdl.io.VideoFrames | list[spdl.io.ImageFrames]
        frames = spdl.io.decode_packets(packets.clone())
        frames = frames[indices]
        elapsed_ref = time.monotonic() - t0
        buffer = spdl.io.convert_frames(frames)
        array_ref = spdl.io.to_numpy(buffer)

        t0 = time.monotonic()
        frames = spdl.io.sample_decode_video(packets, sampling_config=indices)
        elapsed = time.monotonic() - t0
        buffer = spdl.io.convert_frames(frames)
        array = spdl.io.to_numpy(buffer)

        print(f"{elapsed_ref=}, {elapsed=}")
        np.testing.assert_array_equal(array, array_ref, strict=True)

        # should be much faster than 2x
        self.assertGreater(elapsed_ref / 2, elapsed)

    def test_sample_decoding_time_sync(self) -> None:
        """Sample decoding works"""
        # https://stackoverflow.com/questions/63725248/how-can-i-set-gop-size-to-be-a-multiple-of-the-input-framerate
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc "
            '-force_key_frames "expr:eq(mod(n, 25), 0)" '
            "-frames:v 5000 sample.mp4"
        )
        # Note: You can use the following command to check that the generated video has the keyframes
        # at the expected positions:
        # Ref: https://www.reddit.com/r/ffmpeg/comments/k6su5f/how_can_i_get_an_output_of_all_keyframe/
        # Use ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__
        sample = get_sample(cmd)

        indices = list(range(0, 5000, 100))

        packets = spdl.io.demux_video(sample.path)
        t0 = time.monotonic()
        frames: spdl.io.VideoFrames | list[spdl.io.ImageFrames]
        frames = spdl.io.decode_packets(packets.clone())
        frames = frames[indices]
        elapsed_ref = time.monotonic() - t0
        buffer = spdl.io.convert_frames(frames)
        array_ref = spdl.io.to_numpy(buffer)

        t0 = time.monotonic()
        frames = spdl.io.sample_decode_video(packets, sampling_config=indices)
        elapsed = time.monotonic() - t0
        buffer = spdl.io.convert_frames(frames)
        array = spdl.io.to_numpy(buffer)

        print(f"{elapsed_ref=}, {elapsed=}")
        np.testing.assert_array_equal(array, array_ref, strict=True)

        # should be much faster than 2x
        self.assertGreater(elapsed_ref / 2, elapsed)


class TestPacketLen(unittest.TestCase):
    def test_packet_len(self) -> None:
        """VideoPackets length should exclude the preceding packets when timestamp is not None"""
        # 3 seconds of video with only one keyframe at the beginning.
        # Use the following command to check
        # `ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__`
        cmd = f'{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -force_key_frames "expr:eq(n, 0)" -frames:v 75 sample.mp4'
        sample = get_sample(cmd)

        ref_array = spdl.io.to_numpy(spdl.io.load_video(sample.path))

        packets = spdl.io.demux_video(sample.path, timestamp=(1.0, 2.0))
        num_packets = len(packets)

        frames = spdl.io.decode_packets(packets)
        num_frames = len(frames)
        print(f"{num_packets=}, {num_frames=}")
        self.assertEqual(num_packets, 25)
        self.assertEqual(num_frames, 25)

        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        assert_rgb_close(array, ref_array[25:50])

    def test_decode_window_without_filter(self) -> None:
        """Decoding without a filter graph keeps the frames' timestamps and
        applies the time window, as decoding with one does."""
        cmd = f'{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -force_key_frames "expr:eq(n, 0)" -frames:v 75 sample.mp4'
        sample = get_sample(cmd)

        window = (1.0, 2.0)
        ref = spdl.io.decode_packets(spdl.io.demux_video(sample.path, timestamp=window))
        frames = spdl.io.decode_packets(
            spdl.io.demux_video(sample.path, timestamp=window), filter_desc=None
        )
        self.assertEqual(len(ref), 25)
        self.assertEqual(frames.metadata.timestamps, ref.metadata.timestamps)

    @parameterized.expand(
        [
            # Empty ranges: [start, end) where start == end should produce no frames
            ((0.0, 0.0), []),
            ((1.0, 1.0), []),
            ((2.0, 2.0), []),
            ((3.0, 3.0), []),
            # Exact PTS - half-open range [start, end)
            ((0.00, 0.04), [0.00]),
            ((0.00, 0.08), [0.00, 0.04]),
            ((0.00, 0.12), [0.00, 0.04, 0.08]),
            ((0.04, 0.08), [0.04]),
            ((0.04, 0.12), [0.04, 0.08]),
            # In-between PTS - frames at or after start, but before end
            ((0.00, 0.02), [0.00]),
            ((0.02, 0.04), []),
            ((0.04, 0.06), [0.04]),
            # Additional edge cases for half-open range validation
            # End timestamp exactly at frame PTS should exclude that frame
            ((0.00, 0.04), [0.00]),  # Frame at 0.04 is excluded
            ((0.08, 0.12), [0.08]),  # Frame at 0.12 is excluded
            # Ranges that span multiple frames
            ((0.00, 0.16), [0.00, 0.04, 0.08, 0.12]),
            ((0.04, 0.20), [0.04, 0.08, 0.12, 0.16]),
            # Start slightly before a frame PTS should include that frame
            ((0.01, 0.08), [0.04]),
            ((0.03, 0.12), [0.04, 0.08]),
            # End slightly after a frame PTS should include that frame
            ((0.00, 0.041), [0.00, 0.04]),
            ((0.00, 0.081), [0.00, 0.04, 0.08]),
        ]
    )
    def test_demux_window(
        self, timestamp: tuple[int, int], expected: Sequence[float]
    ) -> None:
        """VideoPackets length should exclude the preceding packets when timestamp is not None"""
        # 3 seconds of video, and key frame at every 25th frame (starting at 0).
        # Use the following command to check
        # `ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__`
        # 0.000000,K__
        # 1.000000,K__
        # 2.000000,K__
        # 3.000000,K__
        cmd = f'{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -force_key_frames "expr:not(mod(n,25))" -frames:v 76 sample.mp4'
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path, timestamp=timestamp)
        pts = packets.get_timestamps()
        self.assertEqual(pts, expected)

        # Verify that decoding also respects the timestamp window
        frames = spdl.io.decode_packets(packets)
        frame_pts = frames.metadata.timestamps
        self.assertEqual(len(frame_pts), len(expected))
        for i, frame_pt in enumerate(frame_pts):
            self.assertAlmostEqual(frame_pt, expected[i], places=5)


class TestSparseRgbSelection(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(_core, "_SAMPLE_DECODE_ENABLED", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    @parameterized.expand(
        [
            ("yuv420p", "libx264", "mp4", "bt709", "tv"),
            ("yuv420p", "libx264", "ts", "bt709", "tv"),
            ("yuv444p", "libx264", "mp4", "smpte170m", "tv"),
            ("yuv420p10le", "libx264", "mp4", "bt709", "pc"),
            ("yuv444p12le", "ffv1", "mkv", "bt709", "tv"),
            ("rgb24", "rawvideo", "nut", "bt709", "pc"),
        ]
    )
    def test_rgb_pixels_pts_and_lifetime(
        self, pix_fmt: str, codec: str, extension: str, matrix: str, color_range: str
    ) -> None:
        """Sparse RGB sampling preserves display pixels, PTS and detached ownership."""
        extra = "-x264-params scenecut=0:open-gop=1 -bf 2" if codec == "libx264" else ""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
            f"-i testsrc2=size=64x48:rate=10 -frames:v 40 -g 12 "
            f"-c:v {codec} -pix_fmt {pix_fmt} {extra} "
            f"-colorspace {matrix} -color_range {color_range} sample.{extension}"
        )
        sample = get_sample(cmd)
        for threads in (1, 4):
            config = spdl.io.decode_config(decoder_options={"threads": str(threads)})
            for indices in ([0, 2, 10, 11, 12, 22, 39], [39], list(range(40))):
                with self.subTest(threads=threads, indices=indices):
                    full = spdl.io.decode_packets(
                        spdl.io.demux_video(sample.path),
                        decode_config=config,
                        filter_desc="format=pix_fmts=rgb24",
                    )
                    expected_pts = [full.metadata.timestamps[i] for i in indices]
                    expected = spdl.io.to_numpy(spdl.io.convert_frames(full))[
                        indices
                    ].copy()
                    packets = spdl.io.demux_video(sample.path)
                    selected = spdl.io.sample_decode_video(
                        packets, sampling_config=indices, decode_config=config
                    )
                    self.assertEqual(
                        [f.metadata.timestamps[0] for f in selected], expected_pts
                    )
                    clones = [f.clone() for f in selected]
                    del packets, selected
                    gc.collect()
                    actual = spdl.io.to_numpy(spdl.io.convert_frames(clones))
                    gc.collect()
                    np.testing.assert_array_equal(actual, expected, strict=True)

    def test_fractional_window_and_rgb_fallback_filters(self) -> None:
        """Adjusted window ordinals and per-frame filters give the frames of a
        decoding of the whole group. (A filter that changes the number of
        frames runs on the selected frames only; see `sampling_test.py`.)"""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc2=size=64x48:rate=10 "
            "-frames:v 40 -g 40 -bf 2 -c:v libx264 sample.mp4"
        )
        for desc in (
            "format=pix_fmts=rgb24",
            None,
            "format=pix_fmts=rgb8,format=pix_fmts=rgb24",
            "scale=32:24,format=pix_fmts=rgb24",
            "setpts=PTS+1/TB,format=pix_fmts=rgb24",
        ):
            with self.subTest(filter_desc=desc):
                indices = [0, 4, 14]
                packets = spdl.io.demux_video(sample.path, timestamp=(0.55, 2.05))
                expected: list[spdl.io.ImageFrames] = []
                for split, local in _composite._libspdl._extract_packets_at_indices(
                    packets.clone(), indices
                ):
                    prefix = spdl.io.decode_packets(
                        split, filter_desc=desc, num_frames=max(local) + 1
                    )
                    expected.extend(prefix[i] for i in local)
                selected = spdl.io.sample_decode_video(
                    packets, sampling_config=indices, filter_desc=desc
                )
                # The filter can drop the pts (then NaN in seconds): compare
                # the integer pts.
                self.assertEqual(
                    [f.metadata.pts[0] for f in selected],
                    [f.metadata.pts[0] for f in expected],
                )
                self.assertEqual(len(selected), len(indices))
                actual = spdl.io.to_numpy(spdl.io.convert_frames(selected))
                reference = spdl.io.to_numpy(spdl.io.convert_frames(expected))
                np.testing.assert_array_equal(actual, reference, strict=True)


class TestSampleDecodingWindow(unittest.TestCase):
    def test_sample_decoding_window(self) -> None:
        """sample_decode_video returns the correct frame when timestamps is specified."""
        # 10 seconds of video with only one keyframe at the beginning.
        # Use the following command to check
        # `ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__`
        cmd = f'{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -force_key_frames "expr:eq(n, 0)" -frames:v 250 sample.mp4'
        sample = get_sample(cmd)

        # 250 frames
        ref_array = spdl.io.to_numpy(spdl.io.load_video(sample.path))
        self.assertEqual(len(ref_array), 250)

        # frames from 25 - 50, but internally it holds 0 - 50
        packets = spdl.io.demux_video(sample.path, timestamp=(1.0, 2.0))
        self.assertEqual(len(packets), 25)

        # decode all to verify the pre-condition
        frames: spdl.io.VideoFrames | list[spdl.io.ImageFrames]
        frames = spdl.io.decode_packets(packets.clone())
        self.assertEqual(len(frames), 25)
        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        assert_rgb_close(array, ref_array[25:50])

        # Sample decode should offset the indices
        indices = list(range(0, 25, 2))
        frames = spdl.io.sample_decode_video(packets, sampling_config=indices)
        self.assertEqual(len(indices), 13)
        self.assertEqual(len(frames), 13)
        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        print(f"{array.shape=}, {ref_array[25:50:2].shape=}")
        assert_rgb_close(array, ref_array[25:50:2])

    def test_sample_decoding_window_sync(self) -> None:
        """sample_decode_video returns the correct frame when timestamps is specified."""
        # 10 seconds of video with only one keyframe at the beginning.
        # Use the following command to check
        # `ffprobe -loglevel error -select_streams v:0 -show_entries packet=pts_time,flags -of csv=print_section=0 sample.mp4 | grep K__`
        cmd = f'{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -force_key_frames "expr:eq(n, 0)" -frames:v 250 sample.mp4'
        sample = get_sample(cmd)

        # 250 frames
        ref_array = spdl.io.to_numpy(spdl.io.load_video(sample.path))
        self.assertEqual(len(ref_array), 250)

        # frames from 25 - 50, but internally it holds 0 - 50
        packets = spdl.io.demux_video(sample.path, timestamp=(1.0, 2.0))
        self.assertEqual(len(packets), 25)

        # decode all to verify the pre-condition
        frames: spdl.io.VideoFrames | list[spdl.io.ImageFrames]
        frames = spdl.io.decode_packets(packets.clone())
        self.assertEqual(len(frames), 25)
        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        assert_rgb_close(array, ref_array[25:50])

        # Sample decode should offset the indices
        indices = list(range(0, 25, 2))
        frames = spdl.io.sample_decode_video(packets, sampling_config=indices)
        self.assertEqual(len(indices), 13)
        self.assertEqual(len(frames), 13)
        array = spdl.io.to_numpy(spdl.io.convert_frames(frames))
        print(f"{array.shape=}, {ref_array[25:50:2].shape=}")
        assert_rgb_close(array, ref_array[25:50:2])


class TestSampleDecodeVideoDefaultColorSpace(unittest.TestCase):
    def test_sample_decode_video_default_color_space(self) -> None:
        """sample_decode_video should return rgb24 frames by default."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        self.assertNotEqual(packets.pix_fmt, "rgb24")  # precondition
        frames = spdl.io.sample_decode_video(packets, sampling_config=list(range(10)))

        for f in frames:
            self.assertEqual(f.pix_fmt, "rgb24")

    def test_sample_decode_video_default_color_space_sync(self) -> None:
        """sample_decode_video should return rgb24 frames by default."""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        self.assertNotEqual(packets.pix_fmt, "rgb24")  # precondition
        frames = spdl.io.sample_decode_video(packets, sampling_config=list(range(10)))

        for f in frames:
            self.assertEqual(f.pix_fmt, "rgb24")


class TestSampleDecodeVideoWithWindowedPacketsAndFilter(unittest.TestCase):
    def test_sample_decode_video_with_windowed_packets_and_filter(self) -> None:
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=rate=10 -frames:v 30 sample.mp4"
        sample = get_sample(cmd)

        timestamp = (0.55, 2.05)
        packets = spdl.io.demux_video(sample.path, timestamp=timestamp)
        filter_desc = spdl.io.get_video_filter_desc(
            scale_width=224,
            scale_height=224,
            pix_fmt="rgb24",
        )

        self.assertEqual(len(packets), 15)
        idx = [0, 2, 4, 6, 8, 10, 12, 14]
        frames = spdl.io.sample_decode_video(
            packets, sampling_config=idx, filter_desc=filter_desc
        )
        self.assertEqual(
            [f.metadata.timestamps[0] for f in frames],
            [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
        )


class TestSamplePacketGetTimestamps(unittest.TestCase):
    def test_sample_packet_get_timestamps(self) -> None:
        """The timestamp of each packet can be obtained with get_timestamps method"""
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        ts = packets.get_timestamps()
        np.testing.assert_array_equal(ts, [t / 25 for t in range(10)])


class TestUrl(unittest.TestCase):
    def test_url(self) -> None:
        """Demuxing from bytes reports the address."""
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=rate=10 -frames:v 1 sample.mp4"
        sample = get_sample(cmd)

        with open(sample.path, "rb") as f:
            data = f.read()

        addr = np.frombuffer(data, dtype=np.uint8).ctypes.data
        packets = spdl.io.demux_video(data)
        self.assertIn(f"Bytes: {addr:#x}", str(packets))
