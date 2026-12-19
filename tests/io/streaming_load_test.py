# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any

import numpy as np
import spdl.io
from spdl.io._composite import streaming_load_audio, streaming_load_video

from ..fixture import assert_rgb_close, FFMPEG_CLI, get_sample

# 5 seconds of 25 FPS video (125 frames) with audio.
_CMD = (
    f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc=size=64x48:rate=25 "
    "-f lavfi -i sine=sample_rate=16000 -t 5 -c:v libx264 -g 10 "
    "-pix_fmt yuv420p sample.mp4"
)


def _address(buffer: Any) -> int:
    return spdl.io.to_numpy(buffer).__array_interface__["data"][0]


def _eager_video(src: str, filter_desc: str | None = None) -> np.ndarray:
    if filter_desc is None:
        return spdl.io.to_numpy(spdl.io.load_video(src))
    return spdl.io.to_numpy(spdl.io.load_video(src, filter_desc=filter_desc))


class StreamingLoadVideoTest(unittest.TestCase):
    def test_chunks(self) -> None:
        """Chunks have `num_frames` frames, and together equal the whole video."""
        sample = get_sample(_CMD)
        ref = _eager_video(sample.path)
        for num_frames in (1, 7, 32, 125, 200):
            with self.subTest(num_frames=num_frames):
                chunks = [
                    spdl.io.to_numpy(b)
                    for b in streaming_load_video(sample.path, num_frames)
                ]
                sizes = [len(c) for c in chunks]
                self.assertTrue(all(s == num_frames for s in sizes[:-1]))
                self.assertLessEqual(sizes[-1], num_frames)
                assert_rgb_close(np.concatenate(chunks), ref)

    def test_in_memory_source_and_filter(self) -> None:
        """Bytes sources and custom filters work as in `load_video`."""
        sample = get_sample(_CMD)
        with open(sample.path, "rb") as f:
            data = f.read()
        desc = spdl.io.get_video_filter_desc(
            scale_width=32, scale_height=24, pix_fmt="gray"
        )
        ref = _eager_video(sample.path, desc)
        chunks = [
            spdl.io.to_numpy(b)
            for b in streaming_load_video(data, 50, filter_desc=desc)
        ]
        self.assertEqual([len(c) for c in chunks], [50, 50, 25])
        np.testing.assert_array_equal(np.concatenate(chunks), ref, strict=True)

    def test_no_filter(self) -> None:
        """`filter_desc=None` disables filtering, as in `load_video`."""
        sample = get_sample(_CMD)
        ref = spdl.io.to_numpy(spdl.io.load_video(sample.path, filter_desc=None))
        chunks = [
            spdl.io.to_numpy(b)
            for b in streaming_load_video(sample.path, 64, filter_desc=None)
        ]
        np.testing.assert_array_equal(np.concatenate(chunks), ref, strict=True)

    def test_threads_and_filters(self) -> None:
        """With decoder threads (where the pixel format conversion runs on a
        thread of its own) or without, and with a pixel format conversion or
        another filter, the chunks equal the whole video, timestamps
        included."""
        sample = get_sample(_CMD)
        filters = [
            spdl.io.get_video_filter_desc(pix_fmt="rgb24"),
            spdl.io.get_video_filter_desc(pix_fmt="yuv420p"),
            spdl.io.get_video_filter_desc(scale_width=32, scale_height=24),
        ]
        for threads in ("1", "0"):
            cfg = spdl.io.decode_config(decoder_options={"threads": threads})
            for desc in filters:
                frames = spdl.io.decode_packets(
                    spdl.io.demux_video(sample.path),
                    filter_desc=desc,
                    decode_config=cfg,
                )
                ref_pts = frames.metadata.pts
                ref = spdl.io.to_numpy(spdl.io.convert_frames(frames))
                for num_frames in (1, 32):
                    with self.subTest(
                        threads=threads, desc=desc, num_frames=num_frames
                    ):
                        bufs = list(
                            streaming_load_video(
                                sample.path,
                                num_frames,
                                decode_config=cfg,
                                filter_desc=desc,
                            )
                        )
                        metadata: list[Any] = [b.metadata for b in bufs]
                        pts = [p for m in metadata for p in m.pts]
                        chunks = [spdl.io.to_numpy(b) for b in bufs]
                        self.assertEqual(pts, ref_pts)
                        assert_rgb_close(np.concatenate(chunks), ref)

    def test_errors(self) -> None:
        """Invalid sources raise when iterating, and `num_frames` is checked."""
        with self.assertRaises(ValueError):
            streaming_load_video(b"invalid", 0)
        ite = streaming_load_video(b"invalid", 8)
        with self.assertRaises(RuntimeError):
            next(ite)

    def test_failed_init_is_retried(self) -> None:
        """A failure after opening the source raises again on the next call."""
        sample = get_sample(_CMD)
        ite = streaming_load_video(sample.path, 8, filter_desc="no_such_filter")
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                next(ite)

    def test_exhausted(self) -> None:
        """An exhausted iterator keeps raising `StopIteration`."""
        sample = get_sample(_CMD)
        ite = streaming_load_video(sample.path, 200)
        self.assertEqual(len(spdl.io.to_numpy(next(ite))), 125)
        for _ in range(2):
            with self.assertRaises(StopIteration):
                next(ite)

    def test_storage(self) -> None:
        """With a storage, every chunk is in the storage, and the chunks are the
        same as without a storage, with or without decoder threads, and with a
        pixel format conversion or another filter."""
        sample = get_sample(_CMD)
        filters = {
            spdl.io.get_video_filter_desc(pix_fmt="rgb24"): 64 * 48 * 3,
            spdl.io.get_video_filter_desc(scale_width=32, scale_height=24): 32 * 24 * 3,
        }
        for threads in ("1", "0"):
            cfg = spdl.io.decode_config(decoder_options={"threads": threads})
            for desc, frame_bytes in filters.items():
                for num_frames in (1, 7, 32):
                    with self.subTest(
                        threads=threads, desc=desc, num_frames=num_frames
                    ):
                        kwargs: dict[str, Any] = {
                            "decode_config": cfg,
                            "filter_desc": desc,
                        }
                        refs = list(
                            streaming_load_video(sample.path, num_frames, **kwargs)
                        )
                        storage = spdl.io.cpu_storage(
                            num_frames * frame_bytes, pin_memory=False
                        )
                        address = _address(
                            spdl.io.convert_array(
                                np.zeros(1, np.int64), storage=storage
                            )
                        )
                        chunks = streaming_load_video(
                            sample.path, num_frames, storage=storage, **kwargs
                        )
                        num_chunks = 0
                        for buf, ref in zip(chunks, refs, strict=True):
                            self.assertEqual(_address(buf), address)
                            np.testing.assert_array_equal(
                                spdl.io.to_numpy(buf),
                                spdl.io.to_numpy(ref),
                                strict=True,
                            )
                            metadata: Any = buf.metadata
                            ref_metadata: Any = ref.metadata
                            self.assertEqual(metadata.pts, ref_metadata.pts)
                            num_chunks += 1
                        self.assertEqual(num_chunks, len(refs))

    def test_storage_too_small(self) -> None:
        """A storage smaller than a chunk raises `ValueError` with the bytes of
        the chunk and of the storage."""
        sample = get_sample(_CMD)
        needed = 7 * 64 * 48 * 3
        storage = spdl.io.cpu_storage(needed - 1, pin_memory=False)
        ite = streaming_load_video(sample.path, 7, storage=storage)
        with self.assertRaises(ValueError) as cm:
            next(ite)
        self.assertIs(type(cm.exception), ValueError)
        self.assertEqual(
            str(cm.exception),
            f"storage is too small: the output needs {needed} bytes, "
            f"but storage has {needed - 1} bytes",
        )


class StreamingLoadAudioTest(unittest.TestCase):
    def test_chunks(self) -> None:
        """Chunks together equal the whole audio."""
        sample = get_sample(_CMD)
        ref = spdl.io.to_numpy(spdl.io.load_audio(sample.path))
        desc = f"{spdl.io.get_audio_filter_desc()},asetnsamples=n=1000:p=0"
        for num_frames in (1, 4, 1000):
            with self.subTest(num_frames=num_frames):
                chunks = [
                    spdl.io.to_numpy(b)
                    for b in streaming_load_audio(
                        sample.path, num_frames, filter_desc=desc
                    )
                ]
                # The default filter outputs planar samples: [channels, samples]
                sizes = [c.shape[-1] for c in chunks]
                self.assertLessEqual(set(sizes[:-1]), {num_frames * 1000})
                np.testing.assert_array_equal(
                    np.concatenate(chunks, axis=-1), ref, strict=True
                )


class StreamingLoadNotPublicTest(unittest.TestCase):
    def test_not_exposed_in_spdl_io(self) -> None:
        """The streaming loaders are not part of the public `spdl.io` API yet."""
        for name in ("streaming_load_video", "streaming_load_audio"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(spdl.io, name))
