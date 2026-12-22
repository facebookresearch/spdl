# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
import math
import pickle
import unittest
import warnings
from collections.abc import Callable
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

        self.assertEqual(frames.metadata.tags, {})

    def test_sample_frame_timestamps(self) -> None:
        cmd = (
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        sample = get_sample(cmd)

        packets = spdl.io.demux_video(sample.path)
        meta = spdl.io.decode_packets(packets).metadata

        expected_pts = [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608]
        num, den = meta.time_base

        self.assertEqual(den / num, 12800)
        self.assertEqual(meta.pts, expected_pts)
        self.assertEqual(meta.timestamps, [t * num / den for t in expected_pts])


class TestFramesMetadata(unittest.TestCase):
    """Frames and the buffers converted from them carry `FramesMetadata`."""

    def test_video(self) -> None:
        """The metadata of video frames holds the pts and time base of every frame."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        packets = spdl.io.demux_video(sample.path)
        # All frames are output, in presentation order.
        expected = sorted(packets.get_timestamps())
        frames = spdl.io.decode_packets(packets)
        meta = frames.metadata
        self.assertIsInstance(meta, spdl.io.FramesMetadata)
        num, den = meta.time_base
        self.assertEqual(meta.timestamps, [p * num / den for p in meta.pts])
        self.assertEqual(meta.timestamps, expected)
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
        pts = list(meta.pts)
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
            self.assertEqual(m.pts, [video.metadata.pts[i]])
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

    def test_tags_are_read_only(self) -> None:
        """The tags are read-only, so all views of the metadata stay in sync."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.png"
        )
        frames = spdl.io.decode_packets(
            spdl.io.demux_image(sample.path),
            filter_desc="metadata=mode=add:key=spdl:value=1",
        )
        meta = frames.metadata
        self.assertEqual(meta.tags, {"spdl": "1"})
        tags: Any = meta.tags  # Typed as a read-only `Mapping`.
        with self.assertRaises(TypeError):
            tags["spdl"] = "2"
        self.assertEqual(frames.metadata.tags, {"spdl": "1"})
        converted = spdl.io.convert_frames(frames).metadata
        assert isinstance(converted, spdl.io.FramesMetadata)
        self.assertEqual(converted.tags, {"spdl": "1"})
        # Metadata without tags is still true.
        self.assertTrue(
            spdl.io.decode_packets(spdl.io.demux_image(sample.path)).metadata
        )

    def test_deprecated_dict_access(self) -> None:
        """`ImageFrames.metadata` still answers dictionary access, with a warning.

        `ImageFrames.metadata` was a `dict` of the frame's tags before it
        returned `FramesMetadata`.
        """
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.png"
        )
        # `Any`: the deprecated members are left out of the type stubs.
        meta: Any = spdl.io.decode_packets(
            spdl.io.demux_image(sample.path),
            filter_desc="metadata=mode=add:key=spdl:value=1",
        ).metadata
        tags = meta.tags
        cases: list[tuple[str, Callable[[], object], object]] = [
            ("__getitem__", lambda: meta["spdl"], tags["spdl"]),
            ("get", lambda: meta.get("missing", "x"), tags.get("missing", "x")),
            ("keys", lambda: list(meta.keys()), list(tags.keys())),
            ("items", lambda: list(meta.items()), list(tags.items())),
            ("values", lambda: list(meta.values()), list(tags.values())),
            ("__contains__", lambda: "spdl" in meta, "spdl" in tags),
            ("__iter__", lambda: list(meta), list(tags)),
            ("__len__", lambda: len(meta), len(tags)),
            ("__eq__", lambda: meta == {"spdl": "1"}, tags == {"spdl": "1"}),
        ]
        for name, old, expected in cases:
            with self.subTest(name):
                with self.assertWarnsRegex(
                    DeprecationWarning,
                    rf"`FramesMetadata\.{name}`.*`FramesMetadata\.tags`",
                ):
                    self.assertEqual(old(), expected)
        with self.assertWarns(DeprecationWarning), self.assertRaises(KeyError):
            meta["missing"]
        # Comparing two `FramesMetadata` is not deprecated.
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self.assertEqual(meta, meta)
            self.assertTrue(meta)

    def test_pickle(self) -> None:
        """`FramesMetadata` can be pickled and copied, like the former `dict`."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 1 sample.png"
        )
        meta = spdl.io.decode_packets(
            spdl.io.demux_image(sample.path),
            filter_desc="metadata=mode=add:key=spdl:value=1",
        ).metadata
        # The attributes built on first access are not part of the state.
        self.assertEqual(meta.tags, {"spdl": "1"})
        for name, clone in [
            ("pickle", lambda: pickle.loads(pickle.dumps(meta))),
            ("copy", lambda: copy.copy(meta)),
            ("deepcopy", lambda: copy.deepcopy(meta)),
        ]:
            with self.subTest(name):
                restored = clone()
                self.assertIsInstance(restored, spdl.io.FramesMetadata)
                self.assertIsNot(restored, meta)
                self.assertEqual(restored, meta)
                self.assertEqual(restored.pts, meta.pts)
                self.assertEqual(restored.time_base, meta.time_base)
                self.assertEqual(restored.tags, {"spdl": "1"})


class TestDeprecatedTimingAccessors(unittest.TestCase):
    """The timing accessors of frames still work, with a `DeprecationWarning`.

    They are left out of the type stubs, hence `Any`.
    """

    def _video(self) -> Any:
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 10 sample.mp4"
        )
        return spdl.io.decode_packets(spdl.io.demux_video(sample.path))

    def test_video_get_pts(self) -> None:
        frames = self._video()
        with self.assertWarnsRegex(DeprecationWarning, r"metadata\.pts"):
            pts = frames.get_pts()
        self.assertEqual(pts, frames.metadata.pts)

    def test_video_get_timestamps(self) -> None:
        frames = self._video()
        with self.assertWarnsRegex(DeprecationWarning, r"metadata\.timestamps"):
            timestamps = frames.get_timestamps()
        self.assertEqual(timestamps, frames.metadata.timestamps)

    def test_video_time_base(self) -> None:
        frames = self._video()
        with self.assertWarnsRegex(DeprecationWarning, r"metadata\.time_base"):
            time_base = frames.time_base
        self.assertEqual(time_base, frames.metadata.time_base)

    def test_image_pts(self) -> None:
        image = self._video()[3]
        with self.assertWarnsRegex(DeprecationWarning, r"metadata\.timestamps\[0\]"):
            pts = image.pts
        self.assertEqual(pts, image.metadata.timestamps[0])

    def _check_old_and_new(self, frames: Any) -> None:
        meta = frames.metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.assertEqual(frames.get_pts(), meta.pts)
            self.assertEqual(frames.time_base, meta.time_base)
            old = frames.get_timestamps()
            old += [frames[i].pts for i in range(len(frames))]
        if meta.time_base[0] == 0:
            # Unknown time base (0/1): the old accessors computed 0.0 seconds,
            # the metadata says NaN.
            self.assertEqual(old, [0.0] * len(old))
            self.assertTrue(all(math.isnan(t) for t in meta.timestamps))
        else:
            self.assertEqual(old, meta.timestamps * 2)

    def test_sliced(self) -> None:
        """Old and new agree on sliced frames."""
        frames = self._video()
        for sliced in (frames[2:9:3], frames[1::4], frames[[1, 4, 5]]):
            self._check_old_and_new(sliced)

    def test_streaming(self) -> None:
        """Old and new agree on the frames of a streaming decoder."""
        sample = get_sample(
            f"{FFMPEG_CLI} -hide_banner -y -f lavfi -i testsrc -frames:v 30 sample.mp4"
        )
        # With the default filter, and without a filter.
        for kwargs in ({}, {"filter_desc": None}):
            with self.subTest(**kwargs):
                demuxer = spdl.io.Demuxer(sample.path)
                decoder = spdl.io.Decoder(demuxer.video_codec, **kwargs)
                pts = []
                for packets in demuxer.streaming_demux(
                    demuxer.video_stream_index, num_packets=7
                ):
                    assert isinstance(packets, spdl.io.VideoPackets)
                    for frames in decoder.streaming_decode_packets(packets):
                        self._check_old_and_new(frames)
                        pts += frames.metadata.pts
                for frames in decoder.flush():
                    self._check_old_and_new(frames)
                    pts += frames.metadata.pts
                self.assertEqual(len(pts), 30)
                self.assertEqual(pts, sorted(pts))
