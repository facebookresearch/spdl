# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`downscale_area` gives the mean of each block, rounded as documented."""

import threading
import unittest

import numpy as np
import spdl.io
import torch
from parameterized import parameterized


def _images(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, shape).astype(np.uint8)


def _reference(images: np.ndarray, fh: int, fw: int) -> np.ndarray:
    """The block means of `[N, H, W, C]` images, with the documented rounding."""
    n, h, w, c = images.shape
    blocks = images.reshape(n, h // fh, fh, w // fw, fw, c).astype(np.int64)
    sums = blocks.sum(axis=(2, 4))
    if (fh, fw) == (2, 2):
        return ((sums + 2) >> 2).astype(np.uint8)
    scale = np.float32(1) / np.float32(fh * fw)
    return np.rint(sums.astype(np.float32) * scale).astype(np.uint8)


class DownscaleAreaTest(unittest.TestCase):
    @parameterized.expand([(1,), (3,), (4,)])
    def test_2x2_matches_reference(self, channels: int) -> None:
        """2 x 2 blocks of images with 1, 3 and 4 channels."""
        images = _images((1, 144, 320, channels))

        output = spdl.io.downscale_area(images[0], 2)

        np.testing.assert_array_equal(output, _reference(images, 2, 2)[0])

    def test_2x2_matches_reference_at_every_width(self) -> None:
        """Rows with blocks of 16 output pixels and the rest, and the largest
        values. The images are large and small, which are processed without
        the GIL and with it."""
        for channels in (1, 3, 4):
            for out_width in [*range(1, 41), 160]:
                for height in (2, 96):
                    images = _images(
                        (1, height, 2 * out_width, channels), seed=out_width
                    )
                    for image in (images, np.full_like(images, 255)):
                        output = spdl.io.downscale_area(image[0], 2)

                        np.testing.assert_array_equal(
                            output,
                            _reference(image, 2, 2)[0],
                            err_msg=f"{channels} channels, {height} x {2 * out_width}",
                        )

    @parameterized.expand(
        [((1, 1),), ((2, 1),), ((1, 2),), ((2, 3),), ((3, 3),), ((4, 4),), ((5, 7),)]
    )
    def test_factors_match_reference(self, factors: tuple[int, int]) -> None:
        """Square and non-square blocks."""
        fh, fw = factors
        for channels in (1, 3, 4):
            images = _images((1, fh * 12, fw * 10, channels), seed=channels)

            output = spdl.io.downscale_area(images[0], factors)

            np.testing.assert_array_equal(output, _reference(images, fh, fw)[0])

    def test_2x2_ties_round_up(self) -> None:
        """A 2 x 2 mean between two integers is rounded up."""
        image = np.array([[0, 1, 1, 2, 2, 3], [0, 1, 1, 2, 2, 3]], dtype=np.uint8)

        output = spdl.io.downscale_area(image, 2)

        np.testing.assert_array_equal(output, np.array([[1, 2, 3]], dtype=np.uint8))

    def test_other_ties_round_to_even(self) -> None:
        """Other means between two integers are rounded to the even integer."""
        image = np.array([[1, 2, 3, 6], [2, 3, 4, 7]], dtype=np.uint8)

        output = spdl.io.downscale_area(image, (2, 1))

        # 1.5, 2.5, 3.5 and 6.5
        np.testing.assert_array_equal(output, np.array([[2, 2, 4, 6]], dtype=np.uint8))

    def test_shapes(self) -> None:
        """The output has the number of dimensions of the input."""
        cases = [
            ((144, 320), (72, 160)),
            ((144, 320, 1), (72, 160, 1)),
            ((144, 320, 3), (72, 160, 3)),
            ((180, 320, 4), (90, 160, 4)),
            ((5, 144, 320, 3), (5, 72, 160, 3)),
        ]
        for shape, expected in cases:
            output = spdl.io.downscale_area(np.zeros(shape, dtype=np.uint8), 2)
            self.assertEqual(output.shape, expected)
            self.assertEqual(output.dtype, np.uint8)

    def test_gray_2d_matches_one_channel(self) -> None:
        """`[H, W]` and `[H, W, 1]` give the same values."""
        image = _images((144, 321))

        np.testing.assert_array_equal(
            spdl.io.downscale_area(image, 3)[..., None],
            spdl.io.downscale_area(image[..., None], 3),
        )

    def test_non_contiguous(self) -> None:
        """Views with padded rows, reversed channels or transposed axes."""
        large = _images((150, 340, 3))
        views = [
            large[3:147, 10:330],  # Rows with padding.
            large[3:147, 10:330, ::-1],  # Negative stride.
            large[:144, :144].transpose(1, 0, 2),  # Pixels not contiguous.
            large[::2, ::2][:72, :160],  # Every other row and pixel.
            np.broadcast_to(large[:1, :320], (144, 320, 3)),  # Rows overlap.
        ]
        for view in views:
            expected = _reference(np.ascontiguousarray(view)[None], 2, 2)[0]
            np.testing.assert_array_equal(spdl.io.downscale_area(view, 2), expected)

    def test_does_not_modify_input(self) -> None:
        image = _images((144, 320, 3))
        copy = image.copy()

        spdl.io.downscale_area(image, 2)

        np.testing.assert_array_equal(image, copy)

    def test_batch_matches_one_by_one(self) -> None:
        """A batch and a list give the same values as one call for each image."""
        images = _images((9, 144, 320, 3))
        expected = np.stack([spdl.io.downscale_area(img, 2) for img in images])

        for num_threads in (1, 4, 16):
            np.testing.assert_array_equal(
                spdl.io.downscale_area(images, 2, num_threads=num_threads), expected
            )
            outputs = spdl.io.downscale_area(list(images), 2, num_threads=num_threads)
            self.assertIsInstance(outputs, list)
            np.testing.assert_array_equal(np.stack(outputs), expected)

    def test_list_of_different_images(self) -> None:
        """A list can mix sizes, channels and dimensions."""
        images = [_images((144, 320, 3)), _images((180, 320)), _images((2, 8, 8, 4))]

        outputs = spdl.io.downscale_area(images, 2, num_threads=3)

        for image, output in zip(images, outputs, strict=True):
            np.testing.assert_array_equal(output, spdl.io.downscale_area(image, 2))

    def test_objects_converted_by_numpy(self) -> None:
        """Objects that NumPy converts to uint8 arrays are accepted. A list is
        always a list of images."""

        class Image:
            def __array__(self, dtype=None, copy=None) -> np.ndarray:
                return np.array([[0, 1], [0, 1]], dtype=np.uint8)

        np.testing.assert_array_equal(
            spdl.io.downscale_area(Image(), 2), np.array([[1]], dtype=np.uint8)
        )
        outputs = spdl.io.downscale_area([Image(), Image()], 2)
        self.assertEqual(len(outputs), 2)
        # Python ints become int64, not uint8.
        with self.assertRaisesRegex(ValueError, "uint8"):
            spdl.io.downscale_area([[[0, 1], [0, 1]]], 2)

    def test_empty_list(self) -> None:
        self.assertEqual(spdl.io.downscale_area([], 2), [])

    def test_threads(self) -> None:
        """Calls from many threads at the same time give the same values."""
        images = _images((32, 144, 320, 3))
        expected = _reference(images, 2, 2)
        outputs = [np.empty(0, dtype=np.uint8)] * len(images)

        def run(i: int) -> None:
            for _ in range(20):
                outputs[i] = spdl.io.downscale_area(images[i], 2)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(images))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        np.testing.assert_array_equal(np.stack(outputs), expected)

    def test_tensor_input(self) -> None:
        """CPU tensors are accepted."""
        image = _images((144, 320, 3))

        np.testing.assert_array_equal(
            spdl.io.downscale_area(torch.from_numpy(image), 2),
            spdl.io.downscale_area(image, 2),
        )

    def test_inputs_of_the_common_case(self) -> None:
        """NumPy arrays that are read-only, broadcast or of other types are
        processed as other arrays."""
        image = _images((1, 8, 10, 3))
        expected = _reference(image, 2, 2)[0]
        read_only = image[0].copy()
        read_only.flags.writeable = False
        broadcast = np.broadcast_to(image[0, :1], (8, 10, 3))
        for data, ref in (
            (read_only, expected),
            (broadcast, _reference(np.ascontiguousarray(broadcast)[None], 2, 2)[0]),
            (image[0].view(np.int8).view(np.uint8), expected),
        ):
            np.testing.assert_array_equal(spdl.io.downscale_area(data, 2), ref)
        with self.assertRaisesRegex(ValueError, "uint8"):
            spdl.io.downscale_area(image[0].view(np.int8), 2)

    def test_to_numpy_returns_the_array(self) -> None:
        """`to_numpy` of the output, which is a NumPy array, is the same object."""
        output = spdl.io.downscale_area(_images((4, 4, 3)), 2)
        for _ in range(2):
            self.assertIs(spdl.io.to_numpy(output), output)

    def test_errors(self) -> None:
        image = np.zeros((144, 320, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "uint8"):
            spdl.io.downscale_area(image.astype(np.float32), 2)
        for channels in (2, 5):
            with self.assertRaisesRegex(ValueError, "channels"):
                spdl.io.downscale_area(np.zeros((4, 4, channels), np.uint8), 2)
        for shape in ((8,), (1, 1, 4, 4, 3)):
            with self.assertRaisesRegex(ValueError, "must be"):
                spdl.io.downscale_area(np.zeros(shape, np.uint8), 2)
        with self.assertRaisesRegex(ValueError, r"\(144 x 320\).*multiple"):
            spdl.io.downscale_area(image, 7)
        with self.assertRaisesRegex(ValueError, r"multiple.*data\[:144, :318\]"):
            spdl.io.downscale_area(image, (2, 3))
        batch = np.zeros((8, 145, 320, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, r"data\[:, :144, :320\]"):
            spdl.io.downscale_area(batch, 2)
        for factor in (0, 256, (2, 0)):
            with self.assertRaisesRegex(ValueError, "from 1 to 255"):
                spdl.io.downscale_area(image, factor)
        for factor in (2.0, (2, 2, 2), "2"):
            with self.assertRaisesRegex(TypeError, "factor"):
                spdl.io.downscale_area(image, factor)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "threads"):
            spdl.io.downscale_area(image, 2, num_threads=0)
