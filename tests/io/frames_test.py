# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from typing import Any

import numpy as np
import spdl.io

from ..fixture import FFMPEG_CLI, get_sample


class TestFrames(unittest.TestCase):
    def test_image_frame_metadata(self) -> None:
        """Smoke test for image frame metadata.
        Ideally, we should use images with EXIF data, but ffmpeg
        does not seem to support exif, and I don't want to check-in
        assets data, so just smoke test.
        """
        cmd = f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.jpg"
        sample = get_sample(cmd)

        packets = spdl.io.demux_image(sample.path)
        frames = spdl.io.decode_packets(packets)

        self.assertEqual(frames.metadata, {})

    def test_sample_frame_timestamps(self) -> None:
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        frames = spdl.io.decode_packets(packets)
        print(frames.get_pts())
        print(frames.get_timestamps())
        print(frames.time_base)

        expected_pts = [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608]
        num, den = frames.time_base

        self.assertEqual(den / num, 12800)
        self.assertEqual(frames.get_pts(), expected_pts)
        self.assertEqual(frames.get_timestamps(), [t * num / den for t in expected_pts])


class TestFramesMetadata(unittest.TestCase):
    """Frames and the buffers converted from them carry `FramesMetadata`."""

    def test_video(self) -> None:
        """The metadata of video frames holds the pts and time base of every frame."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        frames = spdl.io.decode_packets(spdl.io.demux_video(sample.path))
        meta = frames.metadata
        self.assertIsInstance(meta, spdl.io.FramesMetadata)
        self.assertEqual(meta.pts, frames.get_pts())
        self.assertEqual(meta.time_base, frames.time_base)
        self.assertEqual(meta.timestamps, frames.get_timestamps())
        self.assertEqual(meta.tags, {})
        # The buffer carries the same metadata.
        self.assertEqual(spdl.io.convert_frames(frames).metadata, meta)
        # A buffer without metadata (from an array) has none.
        self.assertIsNone(spdl.io.convert_array(np.zeros(3, dtype=np.int64)).metadata)

    def test_built_once(self) -> None:
        """The metadata and its attribute values are built once, then reused."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        frames = spdl.io.decode_packets(spdl.io.demux_video(sample.path))
        meta = frames.metadata
        self.assertIs(frames.metadata, meta)
        self.assertIs(meta.pts, meta.pts)
        self.assertIs(meta.timestamps, meta.timestamps)
        self.assertIs(meta.tags, meta.tags)
        # The metadata holds a copy: it outlives the frames.
        pts = frames.get_pts()
        del frames
        self.assertEqual(meta.pts, pts)

    def test_image_batch(self) -> None:
        """A batch of images carries a list, with the metadata of each image."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        video = spdl.io.decode_packets(spdl.io.demux_video(sample.path))
        images = [video[i] for i in (2, 5)]
        expected = [image.metadata for image in images]
        for m, i in zip(expected, (2, 5), strict=True):
            self.assertEqual(m.pts, [video.get_pts()[i]])
        # `convert_frames` consumes the frames.
        meta = spdl.io.convert_frames(images).metadata
        assert isinstance(meta, list)
        self.assertEqual(meta, expected)

    def test_batch_of_different_time_bases(self) -> None:
        """Each item of a batch keeps its own pts and time base."""
        images, samples = [], []
        for rate, frame in ((25, 7), (30, 11)):
            sample = get_sample(
                f"{FFMPEG_CLI} -hide_banner -y -f lavfi "
                f"-i testsrc=rate={rate} -frames:v 12 sample.mp4"
            )
            samples.append(sample)
            video = spdl.io.decode_packets(spdl.io.demux_video(sample.path))
            images.append(video[frame])
        a, b = (image.metadata for image in images)
        self.assertNotEqual(a.time_base, b.time_base)
        meta = spdl.io.convert_frames(images).metadata
        assert isinstance(meta, list)
        self.assertEqual(meta, [a, b])
        self.assertEqual([m.timestamps for m in meta], [a.timestamps, b.timestamps])

    def test_audio(self) -> None:
        """An audio buffer carries the pts of every chunk of samples."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i sine=duration=1 sample.wav"
        )

        def decode() -> spdl.io.AudioFrames:
            return spdl.io.decode_packets(spdl.io.demux_audio(sample.path))

        meta = spdl.io.convert_frames(decode()).metadata
        assert isinstance(meta, spdl.io.FramesMetadata)
        num_chunks = len(meta.pts)
        self.assertGreater(num_chunks, 1)
        self.assertEqual(meta.pts, sorted(meta.pts))
        self.assertEqual(meta.pts[0], 0)
        self.assertEqual(meta.time_base, (1, 44100))
        batch = spdl.io.convert_frames([decode(), decode()]).metadata
        assert isinstance(batch, list)
        self.assertEqual(batch, [meta, meta])

    def test_tags_and_dict_compatibility(self) -> None:
        """`ImageFrames.metadata` still answers dictionary access, on its tags.

        `ImageFrames.metadata` was a `dict` of the frame's tags before it
        returned `FramesMetadata`.
        """
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.png"
        )
        frames = spdl.io.decode_packets(
            spdl.io.demux_image(sample.path),
            filter_desc="metadata=mode=add:key=spdl:value=1",
        )
        meta = frames.metadata
        self.assertEqual(meta.tags, {"spdl": "1"})
        self.assertEqual(meta["spdl"], "1")
        with self.assertRaises(KeyError):
            meta["missing"]
        self.assertIsNone(meta.get("missing"))
        self.assertEqual(meta.get("missing", "x"), "x")
        self.assertIn("spdl", meta)
        self.assertNotIn("missing", meta)
        self.assertEqual(list(meta), ["spdl"])
        self.assertEqual(len(meta), 1)
        self.assertEqual(list(meta.keys()), ["spdl"])
        self.assertEqual(list(meta.values()), ["1"])
        self.assertEqual(list(meta.items()), [("spdl", "1")])
        self.assertEqual(dict(meta), {"spdl": "1"})
        self.assertEqual(meta, {"spdl": "1"})
        self.assertNotEqual(meta, {"other": "1"})
        # The tags are read-only, so all views of the metadata stay in sync.
        tags: Any = meta.tags  # Typed as a read-only `Mapping`.
        with self.assertRaises(TypeError):
            tags["spdl"] = "2"
        self.assertEqual(frames.metadata["spdl"], "1")
        self.assertEqual(spdl.io.convert_frames(frames).metadata, {"spdl": "1"})
        # Metadata without tags is still true.
        self.assertTrue(
            spdl.io.decode_packets(spdl.io.demux_image(sample.path)).metadata
        )
