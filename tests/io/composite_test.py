# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import inspect
import sys
import unittest
from typing import Any
from unittest import mock

import spdl.io
from spdl.io import _composite, _core


class CompositeSignatureTest(unittest.TestCase):
    def test_sample_decoding_enabled_without_optional_extension(self) -> None:
        """Without the optional extension (open-source builds), the sample
        decoding optimizations are enabled."""
        with (
            mock.patch.dict(sys.modules, {"spdl.io.fb": None}),
            mock.patch.object(spdl.io, "_core", _core),
        ):
            del sys.modules["spdl.io._core"]
            core = importlib.import_module("spdl.io._core")
            self.assertIsNot(core, _core)
            self.assertTrue(core._SAMPLE_DECODE_ENABLED)
        self.assertIs(sys.modules["spdl.io._core"], _core)

    def test_loaders_do_not_accept_arbitrary_kwargs(self) -> None:
        """Composite loaders expose only supported keyword arguments."""
        loaders = (
            _composite.load_audio,
            _composite.load_video,
            _composite.load_image,
            _composite.load_image_batch,
        )

        for loader in loaders:
            with self.subTest(loader=loader.__name__):
                parameter_kinds = {
                    parameter.kind
                    for parameter in inspect.signature(loader).parameters.values()
                }
                self.assertNotIn(inspect.Parameter.VAR_KEYWORD, parameter_kinds)


class SampleDecodeSelectionTest(unittest.TestCase):
    """`sample_decode_video` passes the selection, the filter and the sample
    decoding policy to the native decoding."""

    def setUp(self) -> None:
        patcher = mock.patch.object(_core, "_SAMPLE_DECODE_ENABLED", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _packets(self) -> Any:
        packets = mock.MagicMock(spec=_core._libspdl.VideoPackets)
        packets.__len__.return_value = 50
        return packets

    def _decode(self, indices: list[int], **kwargs: Any) -> mock.MagicMock:
        """Call `sample_decode_video` and return the mock of the native call."""
        packets = self._packets()
        with (
            mock.patch.object(
                _core, "_resolve_filter_graph", return_value="graph"
            ) as resolve,
            mock.patch.object(
                _composite._sampling,
                "_resolve_sampling",
                side_effect=lambda _, config: list(config.indices),
            ),
            mock.patch.object(
                _composite._libspdl,
                "_decode_frames_at",
                create=True,
                return_value=[mock.sentinel.frame],
            ) as decode,
        ):
            self.assertEqual(
                spdl.io.sample_decode_video(packets, sampling_config=indices, **kwargs),
                [mock.sentinel.frame],
            )
        self.assertEqual(decode.call_args.args, (packets, indices))
        self.resolve = resolve
        return decode

    def test_rollback_uses_original_split_and_prefix(self) -> None:
        """Disabling the internal policy restores the original grouping and
        decoding of every frame up to the last selected one."""
        with mock.patch.object(_core, "_SAMPLE_DECODE_ENABLED", False):
            kwargs = self._decode([49]).call_args.kwargs
        self.assertEqual(
            kwargs,
            {
                "decode_config": None,
                "filter_desc": "graph",
                "h264_idr_split": False,
                "selected": False,
            },
        )

    def test_enabled_policy_and_validation_order(self) -> None:
        """Decoding reads the cached flag without consulting policy on any
        request, and validates the selection first."""
        with mock.patch.object(
            _core,
            "_is_sample_decode_enabled",
            side_effect=AssertionError("hot-path policy lookup"),
        ) as policy:
            with (
                mock.patch.object(
                    _composite._libspdl, "_decode_frames_at", create=True
                ) as decode,
                self.assertRaises(ValueError),
            ):
                spdl.io.sample_decode_video(self._packets(), sampling_config=[49, 0])
            decode.assert_not_called()
            for _ in range(3):
                kwargs = self._decode([49]).call_args.kwargs
                self.assertTrue(kwargs["h264_idr_split"])
                self.assertTrue(kwargs["selected"])
            policy.assert_not_called()

    def test_format_filters_decode_only_selected_frames(self) -> None:
        """No filter or a pixel format conversion decodes only the selected
        frames, dense or sparse."""
        cases: list[tuple[list[int], str | None]] = [
            (list(range(10)), "format=pix_fmts=rgb24"),
            (list(range(0, 50, 3)), "format=pix_fmts=rgb24"),
            ([0, 2, 19], None),
            ([0, 2, 19], "format=pix_fmts=nv12"),
            ([0, 2, 19], "format=pix_fmts=rgba"),
        ]
        for indices, desc in cases:
            with self.subTest(indices=indices, desc=desc):
                kwargs = self._decode(indices, filter_desc=desc).call_args.kwargs
                self.assertTrue(kwargs["selected"])
                self.assertEqual(
                    kwargs["filter_desc"], None if desc is None else "graph"
                )

    def test_other_filters_use_prefix(self) -> None:
        """Arbitrary filter semantics retain the original path: the filter sees
        every decoded frame up to the last selected one."""
        for desc in (
            "format=pix_fmts=rgb24|rgba",
            "format=pix_fmts=rgb24:color_spaces=bt709",
            "fps=10,format=pix_fmts=rgb24",
            "setpts=PTS+1/TB,format=pix_fmts=rgb24",
            "trim=start_frame=2,format=pix_fmts=rgb24",
            "tpad=stop=2,format=pix_fmts=rgb24",
            "scale=32:24,format=pix_fmts=rgb24",
            "crop=16:16,format=pix_fmts=rgb24",
            " format=pix_fmts=rgb24",
            "format=pix_fmts='rgb24'",
            "split[a][b];[a][b]hstack",
        ):
            with self.subTest(desc=desc):
                self.assertFalse(
                    self._decode([0, 2, 19], filter_desc=desc).call_args.kwargs[
                        "selected"
                    ]
                )

    def test_filters(self) -> None:
        """The default filter converts to RGB; any filter is resolved with the
        codec, and `None` disables filtering."""
        self._decode([3])
        self.assertEqual(
            self.resolve.call_args.args[0], spdl.io.get_video_filter_desc()
        )
        self._decode([3], filter_desc="scale=32:24,format=pix_fmts=rgb24")
        self.assertEqual(
            self.resolve.call_args.args[0], "scale=32:24,format=pix_fmts=rgb24"
        )
        kwargs = self._decode([3], filter_desc=None).call_args.kwargs
        self.assertIsNone(kwargs["filter_desc"])

    def test_invalid_indices_keep_public_errors(self) -> None:
        """Invalid sample requests retain their existing validation errors."""
        for indices in ([], [2, 1]):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    spdl.io.sample_decode_video(
                        self._packets(), sampling_config=indices
                    )


class LoadImageBatchNvjpegTest(unittest.TestCase):
    def test_forwards_memoryview_source(self) -> None:
        """The public loader normalizes and forwards borrowed image data."""
        source = memoryview(b"image")
        device_config = mock.sentinel.device_config

        with mock.patch.object(
            _composite._core,
            "decode_image_nvjpeg",
        ) as decode_image:
            spdl.io.load_image_batch_nvjpeg(
                [source],
                device_config=device_config,
                width=4,
                height=2,
            )

        decode_image.assert_called_once()
        forwarded_sources = decode_image.call_args.args[0]
        self.assertEqual(len(forwarded_sources), 1)
        self.assertIsInstance(forwarded_sources[0], memoryview)
        self.assertIs(forwarded_sources[0].obj, source.obj)
        self.assertEqual(
            decode_image.call_args.kwargs,
            {
                "scale_width": 4,
                "scale_height": 2,
                "device_config": device_config,
                "pix_fmt": "rgb",
            },
        )
