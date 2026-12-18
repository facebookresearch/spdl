# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The arguments of a cached fused function are flattened as before."""

import collections
import inspect
import unittest
from typing import Any

from spdl.io import _fuse

Point = collections.namedtuple("Point", ["x", "y"])


def _f(src, /, other, *srcs, flag=False, **extra):  # noqa: ANN001, ANN002, ANN003
    del src, other, srcs, flag, extra


def _g(src, timestamp=None):  # noqa: ANN001
    del src, timestamp


class FlattenArgsTest(unittest.TestCase):
    def _check(
        self,
        fn: Any,
        sources: set[str],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        expected_mask: list[bool],
    ) -> None:
        leaves: list[Any] = []
        tree = _fuse._flatten((args, kwargs), leaves)
        params = _fuse._get_params(inspect.signature(fn))
        hyp_tree, hyp_leaves, mask = _fuse._flatten_args(
            params, frozenset(sources), args, kwargs
        )
        self.assertEqual(hyp_tree, tree)
        self.assertEqual(len(hyp_leaves), len(leaves))
        for h, r in zip(hyp_leaves, leaves, strict=True):
            self.assertIs(h, r)
        self.assertEqual(mask, expected_mask)

    def test_positional_and_keyword(self) -> None:
        """Sources are the source-type leaves of the declared parameters."""
        self._check(_g, {"src"}, (b"a",), {}, [True])
        self._check(_g, {"src"}, (), {"src": "a.png"}, [True])
        self._check(_g, {"src"}, (b"a", (0.0, 1.0)), {}, [True, False, False])
        self._check(
            _g, {"src"}, (b"a",), {"timestamp": (0.0, 1.0)}, [True, False, False]
        )
        # A declared parameter whose value is not a source type.
        self._check(_g, {"src"}, (3,), {}, [False])
        # A source-type value of a parameter that is not declared.
        self._check(_g, {"src"}, (3,), {"timestamp": b"x"}, [False, False])

    def test_variadic(self) -> None:
        """`*args` and `**kwargs` bind to their parameters."""
        self._check(
            _f,
            {"src", "srcs", "extra"},
            (b"a", b"b", b"c", [b"d", b"e"]),
            {"flag": True, "x": b"f", "y": Point(b"g", 1)},
            [True, False, True, True, True, False, True, True, False],
        )
        self._check(
            _f,
            {"other"},
            (1, {"k": b"a", "l": [2, "b.png"]}),
            {},
            [False, True, False, True],
        )

    def test_nested_and_empty(self) -> None:
        """Nested lists, tuples, namedtuples and dicts, and empty ones."""
        self._check(
            _f,
            {"src"},
            ([b"a", (b"b", {"k": [b"c"]})], [], ()),
            {"extra_dict": {}},
            [True, True, True],
        )
