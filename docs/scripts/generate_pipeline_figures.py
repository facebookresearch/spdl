# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the static pipeline figures used across the documentation.

The figures share the style of the queue animations: rounded boxes for the
steps, dashed frames for stages that run several tasks, and tinted panels
for the processes that the steps run in. Each figure is declared as a row of
nodes, the processes that group them, and the arrows between them.

The figures are cropped to their content and drawn at one scale, so a step
has the same size in every figure. Embed them with the width that this script
logs for each file.

Run with::

    buck2 run fbcode//spdl/docs/scripts:generate_pipeline_figures -- \\
        "$(pwd)/fbcode/spdl/docs/source/_static/data"
"""

from __future__ import annotations

import argparse
import io
import logging
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

logger: logging.Logger = logging.getLogger(__name__)

Point = tuple[float, float]

# The queue animations draw a 1400-unit canvas at 1000 pixels; use the same scale.
SCALE = 1000 / 1400
MARGIN = 24

# Style (matches the queue animations)
INK = "#444444"
IDLE = "#c8c8c8"
TEXT = "#333333"
MUTED = "#777777"
FONT = {"family": "DejaVu Sans", "color": TEXT}
TINTS = {
    "main": "#eaf1fa",
    "sub": "#fcefe3",
    "worker": "#f1ebf8",
}

# Element sizes
SLOT = (112, 34)
SLOT_GAP = 44
BOX_H = 56
GAP = 40
TITLE_H = 52  # Space above the nodes for their titles
GROUP_PAD = 16
GROUP_LABEL_H = 30


@dataclass(frozen=True)
class Node:
    """A step of a pipeline figure.

    ``kind`` is one of:

    - ``"end"``: a source, sink or consumer, drawn with a dark outline.
    - ``"box"``: a single step, with its ``text`` inside the box.
    - ``"stage"``: a stage running several tasks, one box per entry of
      ``slots``; ``None`` draws an ellipsis.
    - ``"queue"``: a queue between steps.
    """

    key: str
    kind: str
    title: str | None = None
    detail: str | None = None
    text: str | None = None
    note: str | None = None
    slots: tuple[str | None, ...] = ()
    slot_tint: str | None = None
    slot_ink: bool = False
    slot_width: float = SLOT[0]
    width: float = 140

    @property
    def span(self) -> float:
        """Width of the node on the canvas."""
        if self.kind == "stage":
            return self.slot_width + 24
        if self.kind == "queue":
            return 2 * 24 + 12
        return self.width

    @property
    def lines(self) -> list[str]:
        return textwrap.wrap(self.text or "", max(8, int((self.width - 16) / 8.5)))


@dataclass(frozen=True)
class Group:
    """A process that runs some of the nodes, drawn as a tinted panel."""

    title: str
    keys: tuple[str, ...]
    tint: str


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    label: str | None = None
    back: bool = False  # Draw from ``dst`` back to ``src``, below the forward arrow
    offset: float = 0.0  # Vertical offset of the arrow from the middle line


@dataclass(frozen=True)
class Figure:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...] = ()
    groups: tuple[Group, ...] = ()
    chain: bool = True  # Connect consecutive nodes unless ``edges`` covers them
    gap: float = GAP


def _threads(prefix: str, count: str = "N") -> tuple[str | None, ...]:
    return (f"{prefix} 1", f"{prefix} 2", None, f"{prefix} {count}")


# ----------------------------------------------------------------- figures
FIGURES: dict[str, Figure] = {
    "pipeline_exec_mt": Figure(
        nodes=(
            Node("src", "end", text="Source", width=100),
            Node("dl", "stage", "Download", "async I/O", slots=_threads("Task")),
            Node("agg", "box", text="Aggregate", width=110),
            Node("tf", "stage", "Transform", "thread pool", slots=_threads("Thread")),
            Node("sink", "end", text="Sink", width=90),
            Node("loop", "end", text="Training loop", width=130),
        ),
        groups=(
            Group(
                "Main process (one interpreter, one GIL)",
                ("src", "dl", "agg", "tf", "sink", "loop"),
                TINTS["main"],
            ),
        ),
    ),
    "pipeline_exec_mtp": Figure(
        nodes=(
            Node("src", "end", text="Source", width=100),
            Node("dl", "stage", "Download", "async I/O", slots=_threads("Task")),
            Node("agg", "box", text="Aggregate", width=110),
            Node("tf", "stage", "Transform", "thread pool", slots=_threads("Thread")),
            Node("sink", "end", text="Sink", width=90),
            Node("gpu", "box", text="GPU transfer", width=120),
            Node("loop", "end", text="Training loop", width=130),
        ),
        edges=(Edge("sink", "gpu", "batches"),),
        groups=(
            Group("Subprocess", ("src", "dl", "agg", "tf", "sink"), TINTS["sub"]),
            Group("Main process", ("gpu", "loop"), TINTS["main"]),
        ),
        gap=48,
    ),
    "pipeline_exec_mp": Figure(
        nodes=(
            Node("src", "end", text="Source", width=100),
            Node("agg", "box", text="Aggregate", width=110),
            Node(
                "workers",
                "stage",
                "Worker processes",
                "I/O + transform",
                slots=_threads("Worker"),
                slot_tint=TINTS["worker"],
            ),
            Node("loop", "end", text="Training loop (GPU)", width=160),
        ),
        edges=(
            Edge("agg", "workers", "IPC"),
            Edge("workers", "loop", "IPC"),
        ),
        groups=(
            Group("Intermediate process", ("src", "agg"), TINTS["sub"]),
            Group("Main process", ("loop",), TINTS["main"]),
        ),
        gap=56,
    ),
    "pipeline_parallelism_stage": Figure(
        nodes=(
            Node("src", "end", text="Source", width=100),
            Node("ipc_in", "queue", "IPC"),
            Node("s1", "stage", "Stage 1", slots=("Process", "Process")),
            Node("ipc_out", "queue", "IPC"),
            Node("s2", "stage", "Stage 2", "thread pool", slots=("Thread", "Thread")),
            Node("s3", "stage", "Stage 3", "thread pool", slots=("Thread", "Thread")),
            Node("sink", "end", text="Sink", width=90),
        ),
        groups=(
            Group("Main process", ("src", "s2", "s3", "sink"), TINTS["main"]),
            Group("Process pool", ("s1",), TINTS["worker"]),
        ),
    ),
    "pipeline_stages_overview": Figure(
        nodes=(
            Node("src", "end", text="Source", width=100),
            Node("acq", "box", text="Acquire data"),
            Node("batch", "box", text="Batch", width=110),
            Node(
                "dec",
                "box",
                text="Decode, preprocess, transfer to GPU and convert to tensor",
                width=230,
            ),
            Node("sink", "end", text="Sink", width=90),
        ),
    ),
    "pipeline_concurrency": Figure(
        nodes=(
            Node("src", "end", text="url_generator", width=130),
            Node(
                "dl",
                "stage",
                "download",
                "concurrency=4",
                slots=tuple(f"download {i}" for i in range(1, 5)),
            ),
            Node(
                "pre",
                "stage",
                "preprocess",
                "concurrency=2",
                slots=("preprocess 1", "preprocess 2"),
            ),
            Node(
                "sink",
                "stage",
                "sink",
                "buffer of 3",
                slots=("result 1", "result 2", "result 3"),
                slot_ink=True,
            ),
        ),
    ),
    "pipeline_parallelism_mt": Figure(
        nodes=(
            Node("loop", "box", text="Event loop", note="main thread", width=150),
            Node(
                "pool",
                "stage",
                "Thread pool",
                slots=_threads("Worker thread", "4"),
                slot_width=150,
            ),
        ),
        edges=(
            Edge("loop", "pool", "schedules tasks", offset=-12),
            Edge("loop", "pool", "returns results", back=True, offset=12),
        ),
        groups=(Group("Process", ("loop", "pool"), TINTS["main"]),),
        gap=150,
    ),
    "pipeline_parallelism_subprocess": Figure(
        nodes=(
            Node("loop", "box", text="Event loop", note="sub thread", width=150),
            Node(
                "pool", "stage", "Thread pool", slots=("Stage 1", "Stage 2", "Stage 3")
            ),
            Node("ipc", "queue", "IPC queue"),
            Node(
                "main",
                "box",
                text="Iterates results",
                note="main thread",
                width=160,
            ),
        ),
        edges=(
            Edge("loop", "pool", "schedules"),
            Edge("pool", "ipc", "results"),
            Edge("ipc", "main", "results"),
        ),
        groups=(
            Group("Subprocess", ("loop", "pool"), TINTS["sub"]),
            Group("Main process", ("main",), TINTS["main"]),
        ),
        gap=64,
    ),
    "pipeline_fleet_metrics": Figure(
        nodes=(
            Node("dl", "box", text="Download", width=120),
            Node("dec", "box", text="Decompress", width=120),
            Node("pre", "box", text="Preprocess", width=120),
            Node("sink", "end", text="Sink", width=90),
        ),
        edges=(
            Edge("dl", "dec", "disaggregate"),
            Edge("dec", "pre", "aggregate"),
            Edge("pre", "sink", "transfer"),
        ),
        gap=110,
    ),
    "pipeline_inference": Figure(
        nodes=(
            Node("fetch", "box", text="Fetch data from remote storage", width=150),
            Node("load", "box", text="Load data and preprocess", width=150),
            Node("h2d", "box", text="Transfer to GPU", width=130),
            Node("infer", "box", text="Run inference", width=130),
            Node("d2h", "box", text="Transfer results to CPU", width=140),
            Node("post", "box", text="Post-process and serialize", width=150),
            Node("send", "end", text="Send results to an external system", width=160),
        ),
        gap=26,
    ),
    "pipeline_pytorch_dataloader": Figure(
        nodes=(
            Node("sampler", "box", text="Sampler", note="indices", width=130),
            Node("dataset", "box", text="Dataset", note="index → Tensor", width=150),
            Node("buffer", "end", text="Prefetch buffer", width=150),
        ),
        groups=(
            Group(
                "PyTorch DataLoader", ("sampler", "dataset", "buffer"), TINTS["main"]
            ),
        ),
    ),
    "pipeline_pytorch_spdl": Figure(
        nodes=(
            Node("src", "end", text="Source", note="iterator", width=110),
            Node("io", "box", text="Stage 1: I/O", note="load from storage", width=160),
            Node(
                "dec", "box", text="Stage 2: Decode", note="image or video", width=160
            ),
            Node(
                "pre",
                "box",
                text="Stage 3: Preprocess",
                note="resize, normalize",
                width=190,
            ),
            Node("sink", "end", text="Sink buffer", width=120),
        ),
        groups=(
            Group("SPDL Pipeline", ("src", "io", "dec", "pre", "sink"), TINTS["main"]),
        ),
    ),
}


# ------------------------------------------------------------------ layout
def _height(node: Node) -> float:
    if node.kind == "stage":
        return SLOT_GAP * (len(node.slots) - 1) + SLOT[1] + 20
    if node.kind == "queue":
        return 40
    return max(BOX_H, 22 + 17 * len(node.lines) + (18 if node.note else 0))


def _group_of(fig: Figure, key: str) -> Group | None:
    return next((g for g in fig.groups if key in g.keys), None)


def _gap(fig: Figure, a: Node, b: Node) -> float:
    """Space between two neighbors, so an arrow label fits between them."""
    labels = [
        e.label for e in fig.edges if e.label and {e.src, e.dst} == {a.key, b.key}
    ]
    needed = max((7.0 * len(label) + 24 for label in labels), default=0.0)
    if _group_of(fig, a.key) != _group_of(fig, b.key):
        needed += 2 * GROUP_PAD + 8
    return max(fig.gap, needed)


@dataclass
class _Layout:
    width: float
    height: float
    mid: float
    titles: float  # Baseline of the node titles
    x: dict[str, float] = field(default_factory=dict)  # Center of each node


def _layout(fig: Figure) -> _Layout:
    group_space = GROUP_LABEL_H + GROUP_PAD if fig.groups else 0
    titles = MARGIN + group_space + 16
    tallest = max(_height(n) for n in fig.nodes)
    has_titles = any(n.title for n in fig.nodes)
    mid = titles + (TITLE_H if has_titles else 0) + tallest / 2
    height = mid + tallest / 2 + (GROUP_PAD if fig.groups else 0) + MARGIN
    lay = _Layout(0, height, mid, titles)
    x = MARGIN + (GROUP_PAD if fig.groups else 0)
    for i, node in enumerate(fig.nodes):
        if i:
            x += _gap(fig, fig.nodes[i - 1], node)
        lay.x[node.key] = x + node.span / 2
        x += node.span
    lay.width = x + (GROUP_PAD if fig.groups else 0) + MARGIN
    return lay


def _span(fig: Figure, lay: _Layout, key: str) -> tuple[float, float]:
    node = next(n for n in fig.nodes if n.key == key)
    return lay.x[key] - node.span / 2, lay.x[key] + node.span / 2


# ----------------------------------------------------------------- drawing
def _rounded(
    ax: Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 2.0,
    ls: str = "-",
    r: float = 9,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            ls=ls,
        )
    )


def _text_block(ax: Axes, x: float, y: float, node: Node) -> None:
    lines = node.lines
    if node.note:
        y -= 9
    for i, line in enumerate(lines):
        dy = (i - (len(lines) - 1) / 2) * 17
        ax.text(x, y + dy, line, ha="center", va="center", fontsize=12.5, **FONT)
    if node.note:
        ny = y + (len(lines) - 1) / 2 * 17 + 18
        ax.text(
            x,
            ny,
            node.note,
            ha="center",
            va="center",
            fontsize=11,
            color=MUTED,
            family="DejaVu Sans",
        )


def _draw_node(ax: Axes, node: Node, lay: _Layout) -> None:
    x, mid = lay.x[node.key], lay.mid
    if node.title:
        ax.text(
            x, lay.titles, node.title, ha="center", va="center", fontsize=14, **FONT
        )
    if node.detail:
        ax.text(
            x,
            lay.titles + 22,
            node.detail,
            ha="center",
            va="center",
            fontsize=12,
            color=MUTED,
            family="DejaVu Sans",
        )
    if node.kind in ("box", "end"):
        edge, h = (INK if node.kind == "end" else IDLE), _height(node)
        _rounded(ax, x - node.width / 2, mid - h / 2, node.width, h, "white", edge)
        _text_block(ax, x, mid, node)
    elif node.kind == "queue":
        w = 2 * 24 + 12
        _rounded(ax, x - w / 2, mid - 20, w, 40, "white", INK)
        ax.plot([x, x], [mid - 14, mid + 14], color=IDLE, lw=1.0)
    else:
        _draw_stage(ax, node, x, mid)


def _draw_stage(ax: Axes, node: Node, x: float, mid: float) -> None:
    h, w = _height(node), node.slot_width
    _rounded(
        ax, x - w / 2 - 12, mid - h / 2, w + 24, h, "none", INK, lw=1.3, ls="--", r=12
    )
    for i, text in enumerate(node.slots):
        y = mid + (i - (len(node.slots) - 1) / 2) * SLOT_GAP
        if text is None:
            for dy in (-8, 0, 8):
                ax.add_patch(Circle((x, y + dy), 1.9, fc=MUTED, ec="none"))
            continue
        _rounded(
            ax,
            x - w / 2,
            y - SLOT[1] / 2,
            w,
            SLOT[1],
            node.slot_tint or "white",
            INK if node.slot_ink else IDLE,
        )
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=11.5,
            color=MUTED,
            family="DejaVu Sans",
        )


def _runs(fig: Figure, group: Group) -> list[list[str]]:
    """Split a group into runs of neighboring nodes; each run gets a panel."""
    runs: list[list[str]] = []
    previous = False
    for node in fig.nodes:
        inside = node.key in group.keys
        if inside and previous:
            runs[-1].append(node.key)
        elif inside:
            runs.append([node.key])
        previous = inside
    return runs


def _draw_group(ax: Axes, fig: Figure, lay: _Layout, group: Group) -> None:
    for keys in _runs(fig, group):
        spans = [_span(fig, lay, k) for k in keys]
        x0 = min(a for a, _ in spans) - GROUP_PAD
        x1 = max(b for _, b in spans) + GROUP_PAD
        y0 = MARGIN + GROUP_LABEL_H
        y1 = lay.height - MARGIN
        _rounded(ax, x0, y0, x1 - x0, y1 - y0, group.tint, "none", lw=0, r=14)
        ax.text(
            x0 + 4,
            MARGIN + GROUP_LABEL_H / 2,
            group.title,
            ha="left",
            va="center",
            fontsize=13,
            color=MUTED,
            family="DejaVu Sans",
            weight="bold",
        )


def _draw_edge(ax: Axes, fig: Figure, lay: _Layout, edge: Edge) -> None:
    left, right = _span(fig, lay, edge.src)[1], _span(fig, lay, edge.dst)[0]
    y = lay.mid + edge.offset
    p0, p1 = (left + 3, y), (right - 3, y)
    if edge.back:
        p0, p1 = p1, p0
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.4)
    )
    if edge.label:
        dy = 12 if edge.back else -12
        ax.text(
            (left + right) / 2,
            y + dy,
            edge.label,
            ha="center",
            va="center",
            fontsize=11,
            color=MUTED,
            family="DejaVu Sans",
        )


def _edges(fig: Figure) -> list[Edge]:
    edges = list(fig.edges)
    if fig.chain:
        covered = {(e.src, e.dst) for e in edges}
        for a, b in zip(fig.nodes, fig.nodes[1:]):
            if (a.key, b.key) not in covered:
                edges.append(Edge(a.key, b.key))
    return edges


def render(fig: Figure) -> Image.Image:
    lay = _layout(fig)
    plot = plt.figure(figsize=(lay.width / 100, lay.height / 100), dpi=100)
    ax = plot.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, lay.width)
    ax.set_ylim(lay.height, 0)
    ax.axis("off")
    for group in fig.groups:
        _draw_group(ax, fig, lay, group)
    for node in fig.nodes:
        _draw_node(ax, node, lay)
    for edge in _edges(fig):
        _draw_edge(ax, fig, lay, edge)
    buf = io.BytesIO()
    plot.savefig(buf, dpi=100, facecolor="white", format="png")
    plt.close(plot)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    size = (round(lay.width * SCALE), round(lay.height * SCALE))
    return image.resize(size, Image.Resampling.LANCZOS)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="Directory to write the PNG files.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    out = Path(_parse_args().output_dir)
    for name, fig in FIGURES.items():
        image = render(fig)
        image.save(out / f"{name}.png")
        logger.info("Wrote %s (%dpx wide)", out / f"{name}.png", image.size[0])


if __name__ == "__main__":
    main()
