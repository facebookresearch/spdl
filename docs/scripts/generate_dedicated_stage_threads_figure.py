# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the figure of ``docs/source/optimization_techniques/dedicated_stage_threads.rst``.

Plots the "Examples from production pipelines" table: the shared pool and
dedicated pools for loader A and loader B. Panels: epoch time, minor page
faults per row, kernel time (per batch for loader A, as the measured range;
CPUs per host for loader B) and peak anonymous memory per host. Every value is
one the page states; bars are means over the runs.

Requires matplotlib. Run from the root of the SPDL repository::

    python docs/scripts/generate_dedicated_stage_threads_figure.py \\
        docs/source/_static/data/dedicated_stage_threads_examples.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

_SHARED = "#d95f02"
_DEDICATED = "#1b9e77"
_WIDTH = 0.36


def _pair(
    ax: Axes,
    x: float,
    shared: float,
    dedicated: float,
    labels: tuple[str, str],
    offset: float,
) -> None:
    """Two bars, shared and dedicated, centred on ``x`` with value labels."""
    for dx, value, label, color in (
        (-_WIDTH / 2, shared, labels[0], _SHARED),
        (_WIDTH / 2, dedicated, labels[1], _DEDICATED),
    ):
        ax.bar(x + dx, value, width=_WIDTH, color=color)
        ax.text(x + dx, value + offset, label, ha="center", va="bottom", fontsize=8)


def _range_pair(
    ax: Axes,
    x: float,
    shared: tuple[float, float],
    dedicated: tuple[float, float],
    offset: float,
) -> None:
    """Two floating bars spanning the measured range of each arm."""
    for dx, (low, high), color in (
        (-_WIDTH / 2, shared, _SHARED),
        (_WIDTH / 2, dedicated, _DEDICATED),
    ):
        ax.bar(x + dx, high - low, bottom=low, width=_WIDTH, color=color)
        ax.text(
            x + dx,
            high + offset,
            f"{low:.2f}-{high:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def _epoch_time(ax: Axes) -> None:
    # Loader A: epochs 2-6. Loader B: warm epoch. Shown relative to the
    # dedicated pool so that both loaders fit one axis.
    _pair(ax, 0, 2444 / 2229 * 100, 100, ("2,444 s\n+9.6%", "2,229 s"), 1)
    _pair(ax, 1, 68.9 / 68.1 * 100, 100, ("68.9 s", "68.1 s"), 1)
    ax.set_xticks([0, 1], ["Loader A\n(epochs 2-6)", "Loader B\n(warm epoch)"])
    ax.set_ylim(0, 130)
    ax.set_ylabel("% of dedicated-pool time")
    ax.set_title("Epoch time")


def _faults(ax: Axes) -> None:
    _pair(ax, 0, 152.5, 90.3, ("152.5", "90.3"), 2)
    _pair(ax, 1, 54.3, 21.8, ("54.3", "21.8"), 2)
    _pair(ax, 2, 29.4, 6.9, ("29.4", "6.9"), 2)
    ax.set_xticks(
        [0, 1, 2],
        ["Loader A\ntransform", "Loader B\nall stages", "Loader B\ntransform"],
    )
    ax.set_ylim(0, 180)
    ax.set_ylabel("Minor faults per row")
    ax.set_title("Minor page faults")


def _kernel_a(ax: Axes) -> None:
    _range_pair(ax, 0, (0.24, 0.26), (0.17, 0.20), 0.005)
    ax.set_xticks([0], ["Loader A\n(epoch 6)"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("Seconds per batch")
    ax.set_title("Transform kernel time")


def _kernel_b(ax: Axes) -> None:
    _pair(ax, 0, 12.9, 11.7, ("12.9", "11.7"), 0.2)
    ax.set_xticks([0], ["Loader B"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(0, 16)
    ax.set_ylabel("CPUs per host")
    ax.set_title("Kernel CPU")


def _memory(ax: Axes) -> None:
    _pair(ax, 0, 935, 877, ("935", "877"), 10)
    _pair(ax, 1, 751, 583, ("751", "583"), 10)
    ax.set_xticks([0, 1], ["Loader A", "Loader B"])
    ax.set_ylim(0, 1100)
    ax.set_ylabel("GiB per host")
    ax.set_title("Peak anonymous memory")


def _render(output: str) -> None:
    fig, axes = plt.subplots(
        1, 5, figsize=(15, 4), gridspec_kw={"width_ratios": [2, 3, 1.2, 1.2, 2]}
    )
    for draw, ax in zip(
        (_epoch_time, _faults, _kernel_a, _kernel_b, _memory), axes, strict=True
    ):
        draw(ax)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (_SHARED, _DEDICATED)]
    fig.legend(
        handles,
        ["Shared pool", "Dedicated pool"],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output, dpi=150, metadata={"Software": None})


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Path of the PNG file to write.")
    return parser.parse_args()


def main() -> None:
    _render(_parse_args().output)


if __name__ == "__main__":
    main()
