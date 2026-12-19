# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import numpy as np
import spdl.io
import spdl.io.utils
from parameterized import parameterized
from spdl.io import get_audio_filter_desc, get_filter_desc

from ..fixture import FFMPEG_CLI, get_sample, load_ref_audio, load_ref_data


def _get_format(sample_fmt: str):
    match sample_fmt:
        case "s16p" | "s16":
            return np.int16, "s16le"
        case "fltp" | "flt":
            return np.float32, "f32le"


class TestLoadAudio(unittest.TestCase):
    @parameterized.expand(
        [
            ("s16p",),
            ("s16",),
            ("fltp",),
            ("flt",),
        ]
    )
    def test_load_audio(self, sample_fmt: str) -> None:
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i sine=sample_rate=8000:frequency=305:duration=5 \
        -f lavfi -i sine=sample_rate=8000:frequency=300:duration=5 \
        -filter_complex amerge  -c:a pcm_s16le sample.wav
        """
        # fmt: on
        sample = get_sample(cmd)

        # pyrefly: ignore [not-iterable]
        dtype, format = _get_format(sample_fmt)
        shape = (40000, 2)

        filter_desc = get_audio_filter_desc(sample_fmt=sample_fmt)
        buffer = spdl.io.load_audio(src=sample.path, filter_desc=filter_desc)
        hyp = spdl.io.to_numpy(buffer)

        ref = load_ref_audio(
            sample.path, shape, filter_desc=filter_desc, format=format, dtype=dtype
        )
        if sample_fmt.endswith("p"):
            ref = ref.T
        np.testing.assert_array_equal(hyp, ref, strict=True)


class TestBatchAudioConversion(unittest.TestCase):
    def test_batch_audio_conversion(self) -> None:
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i sine=sample_rate=8000:frequency=305:duration=5 \
        -f lavfi -i sine=sample_rate=8000:frequency=300:duration=5 \
        -filter_complex amerge  -c:a pcm_s16le sample.wav
        """
        # fmt: on
        sample = get_sample(cmd)
        num_frames = 8_000

        timestamps = [(0, 1), (1, 1.5), (2, 2.7)]

        frames, refs = [], []
        demuxer = spdl.io.Demuxer(sample.path)
        for ts in timestamps:
            packets = demuxer.demux_audio(ts)
            filter_desc = get_filter_desc(packets, num_frames=num_frames)
            frames_ = spdl.io.decode_packets(packets, filter_desc=filter_desc)
            frames.append(frames_)

            ref = load_ref_audio(
                sample.path,
                (num_frames, 2),
                filter_desc=filter_desc,
                format="f32le",
                dtype=np.float32,
            )
            refs.append(ref.T)

        buffer = spdl.io.convert_frames(frames)
        hyp = spdl.io.to_numpy(buffer)
        self.assertEqual(hyp.shape, (3, 2, 8000))

        ref = np.stack(refs)
        np.testing.assert_array_equal(hyp, ref, strict=True)


class TestLoadAudioTimeRange(unittest.TestCase):
    def test_load_mp3_from_start(self) -> None:
        """A time range that starts at 0 decodes a short MP3 completely."""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i sine=sample_rate=44100:frequency=440:duration=0.3 \
        sample.mp3
        """
        # fmt: on
        sample = get_sample(cmd)
        timestamp = (0.0, 10.0)

        ref = spdl.io.to_numpy(spdl.io.load_audio(sample.path))

        filter_desc = get_audio_filter_desc(timestamp=timestamp)
        buffer = spdl.io.load_audio(
            sample.path, timestamp=timestamp, filter_desc=filter_desc
        )
        hyp = spdl.io.to_numpy(buffer)

        np.testing.assert_array_equal(hyp, ref, strict=True)


def _sines(num_channels: int) -> str:
    srcs = "".join(
        f"sine=sample_rate=44100:frequency={300 + 110 * i}:duration=1[a{i}];"
        for i in range(num_channels)
    )
    inputs = "".join(f"[a{i}]" for i in range(num_channels))
    return f"{srcs}{inputs}amerge=inputs={num_channels}"


class TestChannelConversion(unittest.TestCase):
    @parameterized.expand(
        [
            ("stereo_s16_wav", 2, "-c:a pcm_s16le", "sample.wav", 1),
            ("stereo_s32_flac", 2, "-c:a flac -sample_fmt s32", "sample.flac", 1),
            ("5.1_s16_flac", 6, "-c:a flac -sample_fmt s16", "sample.flac", 1),
            ("5.1_s16_flac_to_stereo", 6, "-c:a flac", "sample.flac", 2),
            ("stereo_s16_wav_to_stereo", 2, "-c:a pcm_s16le", "sample.wav", 2),
        ]
    )
    def test_channel_conversion(
        self,
        _: str,
        src_channels: int,
        codec: str,
        filename: str,
        num_channels: int,
    ) -> None:
        """The channel conversion matches ``ffmpeg -ac`` for integer sources."""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i "{_sines(src_channels)}" {codec} {filename}
        """
        # fmt: on
        sample = get_sample(cmd)
        sample_rate = 16000

        filter_desc = get_audio_filter_desc(
            sample_rate=sample_rate, num_channels=num_channels, sample_fmt="flt"
        )
        buffer = spdl.io.load_audio(sample.path, filter_desc=filter_desc)
        hyp = spdl.io.to_numpy(buffer)

        # fmt: off
        ref_cmd = [
            FFMPEG_CLI, "-hide_banner", "-i", sample.path,
            "-ac", str(num_channels), "-ar", str(sample_rate),
            "-f", "f32le", "pipe:",
        ]
        # fmt: on
        ref = load_ref_data(ref_cmd, (-1, num_channels), dtype=np.float32)
        self.assertEqual(hyp.shape, ref.shape)
        np.testing.assert_allclose(hyp, ref, atol=1e-6)

    @parameterized.expand(
        [
            ("aac", 2, "-c:a aac", "sample.m4a", None),
            ("s16_wav", 2, "-c:a pcm_s16le", "sample.wav", None),
            ("5.1_s16_flac", 6, "-c:a flac -sample_fmt s16", "sample.flac", None),
            ("s16_wav_volume", 2, "-c:a pcm_s16le", "sample.wav", "volume=0.5"),
        ]
    )
    def test_integer_sample_fmt(
        self,
        _: str,
        src_channels: int,
        codec: str,
        filename: str,
        filter_desc: str | None,
    ) -> None:
        """With an integer ``sample_fmt``, the gain matches ``ffmpeg -ac``
        for integer output, and the filters run before the quantization."""
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i "{_sines(src_channels)},volume=7" {codec} {filename}
        """
        # fmt: on
        sample = get_sample(cmd)

        desc = get_audio_filter_desc(
            sample_rate=16000,
            num_channels=1,
            sample_fmt="s16",
            filter_desc=filter_desc,
        )
        hyp = spdl.io.to_numpy(spdl.io.load_audio(sample.path, filter_desc=desc))

        af = [] if filter_desc is None else ["-af", filter_desc]
        # fmt: off
        ref_cmd = [
            FFMPEG_CLI, "-hide_banner", "-i", sample.path, *af,
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            "-f", "s16le", "pipe:",
        ]
        # fmt: on
        ref = load_ref_data(ref_cmd, (-1, 1), dtype=np.int16)
        self.assertEqual(hyp.dtype, np.int16)
        self.assertEqual(hyp.shape, ref.shape)
        # Before FFmpeg 7, the CLI resamples s16 input in s16, which rounds
        # differently by up to 6 LSB. A wrong gain differs by thousands.
        np.testing.assert_allclose(hyp, ref, atol=8)

    def test_integer_sample_fmt_no_clipping(self) -> None:
        """The normalized gain does not clip a full-scale in-phase stereo signal."""
        src = "sine=sample_rate=44100:frequency=300:duration=1,volume=8"
        # fmt: off
        cmd = f"""
        {FFMPEG_CLI} -hide_banner -y \
        -f lavfi -i "{src},pan=stereo|c0=c0|c1=c0" -c:a pcm_s16le sample.wav
        """
        # fmt: on
        sample = get_sample(cmd)

        desc = get_audio_filter_desc(num_channels=1, sample_fmt="s16")
        hyp = spdl.io.to_numpy(spdl.io.load_audio(sample.path, filter_desc=desc))

        desc = get_audio_filter_desc(sample_fmt="s16")
        ref = spdl.io.to_numpy(spdl.io.load_audio(sample.path, filter_desc=desc))
        self.assertEqual(hyp.shape, (ref.shape[0], 1))
        np.testing.assert_allclose(hyp[:, 0], ref[:, 0], atol=1)
