# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, cast, Union
from unittest.mock import MagicMock, patch

import spdl.io._transfer
import torch
from spdl.io import transfer_tensor_h2d
from spdl.io._transfer import _recursive_apply


def fn(x: int) -> int:
    return 2 * x


@dataclass
class _Item:
    x: int
    y: int
    z: Union[int, "_Item"] = field(default=1, init=False)


class TestRecursiveApply(unittest.TestCase):
    def test_recursive_apply_basic(self) -> None:
        obj: Any = (1, 2, 3)
        self.assertEqual(_recursive_apply(fn, obj), (2, 4, 6))

        obj = [4, 5, 6]
        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), [8, 10, 12])

        obj = {"a": 7, "b": 8}
        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), {"a": 14, "b": 16})

        obj = defaultdict(list)
        obj["a"].append(9)
        obj["b"].append(10)

        ref = defaultdict(list)
        ref["a"].append(18)
        ref["b"].append(20)

        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), ref)

        obj = _Item(11, 12)
        ref_item = _Item(22, 24)
        ref_item.z = fn(cast(int, ref_item.z))
        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), ref_item)

    def test_recursive_apply_nested(self) -> None:
        obj: Any = (1, 2, (3, 4, 5), 6)
        self.assertEqual(_recursive_apply(fn, obj), (2, 4, (6, 8, 10), 12))

        obj = [1, 2, [3, 4, 5], 6]
        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), [2, 4, [6, 8, 10], 12])

        obj = {"a": 1, "b": 2, "c": [3, 4, 5], "d": 6}
        self.assertEqual(
            # pyrefly: ignore [bad-argument-type]
            _recursive_apply(fn, obj),
            {"a": 2, "b": 4, "c": [6, 8, 10], "d": 12},
        )

        obj = (1, 2, (3, 4, (5, 6, 7), 8), 9)
        self.assertEqual(
            # pyrefly: ignore [bad-argument-type]
            _recursive_apply(fn, obj),
            (2, 4, (6, 8, (10, 12, 14), 16), 18),
        )

        obj = [1, 2, [3, 4, [5, 6, [7, 8, 9]]], 10]
        self.assertEqual(
            # pyrefly: ignore [bad-argument-type]
            _recursive_apply(fn, obj),
            [2, 4, [6, 8, [10, 12, [14, 16, 18]]], 20],
        )

        obj = {
            "a": 1,
            "b": 2,
            "c": {"d": 3, "e": 4, "f": {"g": 5, "h": 6, "i": 7}},
            "j": 8,
        }
        self.assertEqual(
            # pyrefly: ignore [bad-argument-type]
            _recursive_apply(fn, obj),
            {
                "a": 2,
                "b": 4,
                "c": {"d": 6, "e": 8, "f": {"g": 10, "h": 12, "i": 14}},
                "j": 16,
            },
        )

        obj = _Item(1, 2)
        obj.z = _Item(5, 6)
        ref = _Item(2, 4)
        ref.z = _Item(10, 12)
        cast(_Item, ref.z).z = 2
        # pyrefly: ignore [bad-argument-type]
        self.assertEqual(_recursive_apply(fn, obj), ref)


class TestGpuTransfer(unittest.TestCase):
    @patch("torch.cuda.Event")
    @patch("torch.cuda.stream")
    @patch("torch.cuda.Stream")
    @patch("torch.cuda.device_count")
    @patch("torch.cuda.device")
    def test_gpu_transfer(
        self,
        mock_device,
        mock_device_count,
        mock_Stream,
        mock_stream_func,
        mock_Event,
    ) -> None:
        """The data is transferred to CUDA asynchronously.

        transfer_tensor_h2d() does the following 5 things.

        1. Create CUDA stream. (call torch.cuda.Stream with cuda device)
        2. Activate the stream. (call torch.cuda.stream with 1)
        3. `pin_memory` is called.
        4. `to` is called with CUDA device and non_blocking=True
        5. A blocking event is recorded on the stream, and the host waits for it.
        """

        def _test():
            self.assertFalse(hasattr(spdl.io._transfer._THREAD_LOCAL, "transfer"))

            mock_stream_obj = MagicMock()
            device = torch.device("cuda:0")
            data = torch.zeros((3, 4, 5))

            mock_device_count.return_value = 1
            mock_Stream.return_value = mock_stream_obj
            with (
                patch.object(data, "pin_memory", return_value=data) as mock_pin_memory,
                patch.object(data, "to", return_value=data) as mock_to,
            ):
                _ = transfer_tensor_h2d({"foo": data})
                # Check 3
                mock_pin_memory.assert_called_once()
                # Check 4
                mock_to.assert_called_once_with(device, non_blocking=True)

            # check 1
            mock_Stream.assert_called_once_with(device)
            # check 2
            mock_stream_func.assert_called_once_with(mock_stream_obj)
            # Check 5
            mock_Event.assert_called_once_with(blocking=True)
            mock_Event.return_value.record.assert_called_once_with(mock_stream_obj)
            mock_Event.return_value.synchronize.assert_called_once()
            mock_stream_obj.synchronize.assert_not_called()

            self.assertTrue(hasattr(spdl.io._transfer._THREAD_LOCAL, "transfer"))

        with ThreadPoolExecutor(max_workers=1) as exec:
            exec.submit(_test).result()


class TestD2HWait(unittest.TestCase):
    @patch("torch.cuda.Event")
    @patch("torch.cuda.stream")
    def test_d2h_waits_on_blocking_event(self, mock_stream_func, mock_Event) -> None:
        """D2H waits for its copies with a blocking event on the copy stream."""
        stream = MagicMock()
        producer_event = MagicMock()
        # A CPU "source device" lets the copy run without a GPU.
        transfer = spdl.io._transfer._AsyncD2HTransfer(torch.device("cpu"), stream)
        data = torch.arange(4)
        result = transfer({"x": data}, producer_event)

        self.assertTrue(torch.equal(result["x"], data))
        stream.wait_event.assert_called_once_with(producer_event)
        mock_Event.assert_called_once_with(blocking=True)
        mock_Event.return_value.record.assert_called_once_with(stream)
        mock_Event.return_value.synchronize.assert_called_once()
        stream.synchronize.assert_not_called()


class TestDeprecatedTransferTensor(unittest.TestCase):
    def test_deprecated_lookup_warns_and_aliases_h2d(self) -> None:
        """Each deprecated-name lookup warns at the caller and returns H2D."""
        for _ in range(2):
            with self.assertWarnsRegex(FutureWarning, "transfer_tensor_h2d") as warning:
                deprecated = getattr(spdl.io, "transfer_tensor")  # noqa: B009 - Runtime-only alias is absent from the type stub.

            self.assertIs(deprecated, transfer_tensor_h2d)
            self.assertEqual(warning.filename, __file__)

    def test_deprecated_import_warns_and_aliases_h2d(self) -> None:
        """Importing the deprecated name still works and emits a warning."""
        namespace: dict[str, object] = {}

        with self.assertWarnsRegex(FutureWarning, "transfer_tensor_h2d"):
            exec("from spdl.io import transfer_tensor as deprecated", namespace)

        self.assertIs(namespace["deprecated"], transfer_tensor_h2d)

    def test_deprecated_name_forwards_to_h2d(self) -> None:
        """The resolved alias retains the H2D signature without call-time warnings."""
        batch = {"value": object()}
        expected = {"result": object()}
        with self.assertWarns(FutureWarning):
            deprecated = getattr(spdl.io, "transfer_tensor")  # noqa: B009 - Runtime-only alias is absent from the type stub.
        with patch("spdl.io._transfer._get_transfer_func") as mock_get_transfer:
            mock_get_transfer.return_value.return_value = expected
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                actual = deprecated(batch, num_caches=7)

        self.assertIs(actual, expected)
        self.assertEqual(caught, [])
        mock_get_transfer.assert_called_once_with(7)
        mock_get_transfer.return_value.assert_called_once_with(batch)

    def test_h2d_lookup_does_not_warn(self) -> None:
        """Looking up the replacement API does not emit a deprecation warning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            replacement = spdl.io.transfer_tensor_h2d

        self.assertIs(replacement, transfer_tensor_h2d)
        self.assertEqual(caught, [])

    def test_deprecated_name_is_not_advertised(self) -> None:
        """The deprecated name is omitted from the advertised public API."""
        self.assertNotIn("transfer_tensor", spdl.io.__all__)
        self.assertNotIn("transfer_tensor", dir(spdl.io))
        self.assertIn("transfer_tensor_h2d", spdl.io.__all__)
        self.assertIn("transfer_tensor_h2d", dir(spdl.io))

    def test_unknown_name_raises_attribute_error(self) -> None:
        """Unknown module attributes retain the standard AttributeError behavior."""
        with self.assertRaisesRegex(AttributeError, "transfer_tensor_missing"):
            getattr(spdl.io, "transfer_tensor_missing")  # noqa: B009 - Unknown attribute is absent from the type stub.
