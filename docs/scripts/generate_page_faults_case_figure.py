# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the summary figure of ``docs/source/case_studies/page_faults.rst``.

Two comparisons, each on its own code base: on the older base, the original
loader against the first build of the new pipeline (one run each); on the
newer base, the original loader (three runs) against the final configuration
(three runs). Panels: kernel CPU per host, and minor faults per row for the
whole loader and for the transform stage. Bars are means; lines span the runs.
Every value is one the case study states.

Requires matplotlib. Run from the root of the SPDL repository::

    python docs/scripts/generate_page_faults_case_figure.py \\
        docs/source/_static/data/case_page_faults_summary.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

_OLD_ORIGINAL = "#bdbdbd"
_INITIAL = "#d95f02"
_NEW_ORIGINAL = "#757575"
_FINAL = "#1b9e77"
_COLORS = (_OLD_ORIGINAL, _INITIAL, _NEW_ORIGINAL, _FINAL)
_LABELS = (
    "Older base: original loader",
    "Older base: first build",
    "Newer base: original loader",
    "Newer base: final configuration",
)
# Bar positions: the two bases are separated by a gap.
_X = (0.0, 1.0, 2.6, 3.6)


def _bar(
    ax: Axes, x: float, runs: tuple[float, ...], color: str, width: float
) -> float:
    """A bar at the mean of ``runs`` with a line over their range. Returns the top."""
    mean = sum(runs) / len(runs)
    ax.bar(x, mean, color=color, width=width)
    low, high = min(runs), max(runs)
    if low != high:
        ax.plot([x, x], [low, high], color="black", linewidth=1.2)
        for y in (low, high):
            ax.plot(
                [x - width / 6, x + width / 6], [y, y], color="black", linewidth=1.2
            )
    return max(mean, high)


# Runs per arm, in the order of _LABELS.
_KERNEL_CPUS = ((13.3,), (20.4,), (13.8, 14.3, 14.8), (11.6, 11.5, 11.9))
_FAULTS = {
    "Whole loader": ((86.3,), (211.1,), (79.1, 77.1, 84.9), (22.0, 21.9, 21.5)),
    "Transform": ((56.8,), (114.0,), (50.8, 47.5, 52.9), (6.7, 7.2, 6.8)),
}


def _kernel_cpu(ax: Axes) -> None:
    for x, runs, color in zip(_X, _KERNEL_CPUS, _COLORS, strict=True):
        top = _bar(ax, x, runs, color, 0.8)
        ax.text(x, top + 0.4, f"{sum(runs) / len(runs):.1f}", ha="center", va="bottom")
    ax.set_xticks([0.5, 3.1], ["Older base", "Newer base"])
    ax.set_ylim(0, 24)
    ax.set_ylabel("CPUs per host")
    ax.set_title("Kernel CPU (warm caches)")


def _faults(ax: Axes) -> None:
    width = 0.2
    for g, arms in enumerate(_FAULTS.values()):
        for i, runs in enumerate(arms):
            x = g + (i - 1.5) * width + (0.06 if i >= 2 else -0.06)
            top = _bar(ax, x, runs, _COLORS[i], width)
            ax.text(
                x,
                top + 3,
                f"{sum(runs) / len(runs):.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(range(len(_FAULTS)), list(_FAULTS))
    ax.set_ylim(0, 240)
    ax.set_ylabel("Minor faults per row")
    ax.set_title("Minor faults per row")


def _render(output: str) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [3, 4]}
    )
    _kernel_cpu(left)
    _faults(right)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in _COLORS]
    fig.legend(handles, _LABELS, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(output, dpi=150, metadata={"Software": None})


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Path of the PNG file to write.")
    return parser.parse_args()


def main() -> None:
    _render(_parse_args().output)


if __name__ == "__main__":
    main()
