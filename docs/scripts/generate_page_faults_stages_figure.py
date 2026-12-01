# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the per-stage figure of ``docs/source/case_studies/page_faults.rst``.

Minor faults per row of the read, transform and collate stages, for the
original loader and the first build of the new pipeline on the same code base
(one run each). Every value is one the case study states.

Requires matplotlib. Run from the root of the SPDL repository::

    python docs/scripts/generate_page_faults_stages_figure.py \\
        docs/source/_static/data/case_page_faults_stages.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

_ORIGINAL = "#bdbdbd"
_INITIAL = "#d95f02"
_WIDTH = 0.36

# Minor faults per row: (original loader, first build).
_STAGES = {
    "Cache read": (9.7, 62.2),
    "Transform": (56.8, 114.0),
    "Collate": (14.5, 29.0),
}


def _render(output: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for x, (original, initial) in enumerate(_STAGES.values()):
        for dx, value, color in (
            (-_WIDTH / 2, original, _ORIGINAL),
            (_WIDTH / 2, initial, _INITIAL),
        ):
            ax.bar(x + dx, value, width=_WIDTH, color=color)
            ax.text(x + dx, value + 2, f"{value:.1f}", ha="center", va="bottom")
    ax.set_xticks(range(len(_STAGES)), list(_STAGES))
    ax.set_ylim(0, 130)
    ax.set_ylabel("Minor faults per row")
    ax.set_title("Minor faults per row by stage")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (_ORIGINAL, _INITIAL)]
    ax.legend(handles, ["Original loader", "First build"], frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=150, metadata={"Software": None})


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Path of the PNG file to write.")
    return parser.parse_args()


def main() -> None:
    _render(_parse_args().output)


if __name__ == "__main__":
    main()
