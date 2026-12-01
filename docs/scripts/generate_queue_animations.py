# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the queue animations for the optimization workflow pages.

Each scenario is a linear pipeline: a source, one or more stages (optionally
ending with an aggregation into batches), and the foreground loop (for
example, the training loop) that consumes the output.
A bounded queue sits between every pair of neighbors. The animation shows
when a task waits to put its result because the queue ahead is full, and
when a task waits to get its input because the queue behind is empty. These
are the conditions that the queue statistics (put time, get time and
occupancy) measure.

The pipeline is a small time-stepped simulation: a finished task puts its
result when the downstream queue has room, and an idle task gets the next
item when the upstream queue has one. The loop length is the period of the
steady state found by the simulation, so the animation loops seamlessly.

Run with::

    buck2 run fbcode//spdl/docs/scripts:generate_queue_animations -- \\
        "$(pwd)/fbcode/spdl/docs/source/_static/data"
"""

from __future__ import annotations

import argparse
import copy
import io
import logging
import math
from collections.abc import Mapping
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

# Timing (simulated time is in milliseconds)
STEP = 0.25  # Simulation step
WARMUP = 1200.0  # Simulated time before the loop starts (steady state)
MOVE = 3.0  # Display time of an item travelling between two places
WALL_PER_MS = 40  # Wall-clock milliseconds per simulated millisecond
FRAME_MS = 60  # GIF frame delays are stored in 10 ms units
MIN_LOOP_MS = 2400  # Repeat short periods so the loop is not too fast
QUEUE_SIZE = 2

# Canvas
WIDTH = 1400
OUT_WIDTH = 1000
NUM_COLORS = 96

# Style (matches the other SPDL figures)
INK = "#444444"
IDLE = "#c8c8c8"
TEXT = "#333333"
MUTED = "#777777"
RAW = "#9a9a9a"
PUT_WAIT = "#b5651d"
QUEUE_READY = "#5f9f5f"  # A queue that has the next item available
QUEUE_EMPTY = "#c95a57"  # An empty queue
FONT = {"family": "DejaVu Sans", "color": TEXT}
FILLS = ("#a1c4e8", "#78a6b0", "#f9ca9c", "#c9b3e0")
DONES = ("#5b8fc7", "#3f7f8c", "#e8964a", "#8a6bb8")
FOREGROUND_FILL = "#9a9a9a"

# Element sizes
SLOT = (112, 40)
SLOT_GAP = 54
QUEUE_CELL = 24
QUEUE_H = 40
SOURCE_W = 96
FOREGROUND_W = 120
GAP = 34


@dataclass(frozen=True)
class Stage:
    name: str
    duration: float  # Per item, in milliseconds
    concurrency: int = 1
    aggregate: int = 0  # Batch size, for a stage that aggregates items

    @property
    def tasks(self) -> int:
        """Number of task slots; an aggregate stage collects into a batch instead."""
        return 0 if self.aggregate else self.concurrency


@dataclass(frozen=True)
class Scenario:
    stages: tuple[Stage, ...]
    foreground: float  # Time the foreground spends per item
    put_get_labels: bool = False  # For the static structure figure


SCENARIOS: dict[str, Scenario] = {
    "queue_overview": Scenario(
        (Stage("Stage 1", 15, 3), Stage("Stage 2", 40, 2)), foreground=10
    ),
    "queue_single_fast": Scenario((Stage("Op", 25),), foreground=30),
    "queue_single_slow": Scenario((Stage("Op", 35),), foreground=30),
    "queue_multi_fast_to_slow": Scenario(
        (Stage("Op 1", 10), Stage("Op 2", 25), Stage("Op 3", 40)), foreground=30
    ),
    "queue_multi_slow_to_fast": Scenario(
        (Stage("Op 1", 40), Stage("Op 2", 25), Stage("Op 3", 10)), foreground=30
    ),
    "queue_multi_concurrency": Scenario(
        (Stage("Op 1", 10), Stage("Op 2", 25), Stage("Op 3", 40, 2)), foreground=30
    ),
    "queue_multi_concurrency3": Scenario(
        (Stage("Op 1", 10), Stage("Op 2", 25), Stage("Op 3", 40, 3)), foreground=30
    ),
    "queue_agg_optimal": Scenario(
        (Stage("Op 1", 6), Stage("Aggregate", 0, aggregate=4)), foreground=30
    ),
    "queue_agg_nonoptimal": Scenario(
        (Stage("Op 1", 6), Stage("Aggregate", 0, aggregate=6)), foreground=30
    ),
}

# Static figures of the pipeline structure, with the put and get labelled.
STRUCTURES: dict[str, str] = {
    "queue_single_structure": "queue_single_fast",
    "queue_multi_structure": "queue_multi_fast_to_slow",
    "queue_agg_structure": "queue_agg_optimal",
}


# --------------------------------------------------------------------- utils
def _lerp(a: Point, b: Point, f: float) -> Point:
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


def _ease(f: float) -> float:
    f = min(max(f, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * f)


def _route(a: Point, b: Point, via: Point | None, f: float) -> Point:
    """Position along ``a -> via -> b`` at eased fraction ``f``."""
    f = _ease(f)
    if via is None:
        return _lerp(a, b, f)
    d1, d2 = math.dist(a, via), math.dist(via, b)
    k = f * (d1 + d2)
    if k <= d1:
        return _lerp(a, via, k / d1 if d1 else 1.0)
    return _lerp(via, b, (k - d1) / d2 if d2 else 1.0)


def _box(
    ax: Axes,
    center: Point,
    size: tuple[float, float],
    fill: str | None,
    edge: str | None = None,
) -> None:
    (cx, cy), (w, h) = center, size
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=9",
            fc=(fill + "55") if fill else "white",
            ec=edge or fill or IDLE,
            lw=2.0,
        )
    )


def _frame(ax: Axes, x0: float, y0: float, w: float, h: float) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=12",
            fc="none",
            ec=INK,
            lw=1.3,
            ls="--",
        )
    )


def _arrow(ax: Axes, p0: Point, p1: Point, label: str | None = None) -> None:
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.4)
    )
    if label:
        mid = _lerp(p0, p1, 0.5)
        ax.text(
            mid[0],
            mid[1] - 12,
            label,
            ha="center",
            va="center",
            fontsize=11,
            color=MUTED,
            family="DejaVu Sans",
        )


def _cluster(ax: Axes, center: Point, color: str, size: int) -> None:
    """Draw a batch of ``size`` items as a compact group of dots."""
    cols = math.ceil(size / 2)
    for k in range(size):
        row, col = divmod(k, cols)
        x = center[0] + (col - (cols - 1) / 2) * 8
        y = center[1] + (row - 0.5) * 8
        ax.add_patch(Circle((x, y), 3.6, fc=color, ec="white", lw=0.6, zorder=5))


def _draw_item(ax: Axes, center: Point, color: str, size: int) -> None:
    if size > 1:
        _cluster(ax, center, color, size)
    else:
        _dot(ax, center, color)


def _dot(ax: Axes, center: Point, color: str) -> None:
    ax.add_patch(Circle(center, 7.0, fc=color, ec="white", lw=1.0, zorder=5))


# ------------------------------------------------------------------ layout
@dataclass
class _Layout:
    height: float
    mid: float
    source_x: float
    queue_x: list[float]  # One per queue, the source queue first
    stage_x: list[float]
    foreground_x: float
    slot_y: list[list[float]]

    def queue_cell(self, queue: int, k: int) -> Point:
        """Position of the ``k``-th item in a queue; item 0 is the next to leave."""
        x = self.queue_x[queue] + (QUEUE_SIZE - 1) / 2 * QUEUE_CELL - k * QUEUE_CELL
        return (x, self.mid)

    def slot_point(self, stage: int, i: int, f: float) -> Point:
        inset = SLOT[0] / 2 - 16
        x, y = self.stage_x[stage], self.slot_y[stage][i]
        return _lerp((x - inset, y), (x + inset, y), f)

    def tray_point(self, stage: int, k: int, size: int) -> Point:
        """Position of the ``k``-th item collected by an aggregate stage."""
        x = self.stage_x[stage] + (k - (size - 1) / 2) * 16
        return (x, self.slot_y[stage][0])

    def stage_entry(self, stage: int) -> Point:
        return (self.stage_x[stage] - SLOT[0] / 2 - 12, self.mid)

    def stage_exit(self, stage: int) -> Point:
        return (self.stage_x[stage] + SLOT[0] / 2 + 12, self.mid)

    def foreground_point(self, f: float) -> Point:
        inset = FOREGROUND_W / 2 - 16
        x = self.foreground_x
        return _lerp((x - inset, self.mid), (x + inset, self.mid), f)

    def source_point(self) -> Point:
        return (self.source_x + SOURCE_W / 2 - 16, self.mid)


def _layout(scenario: Scenario) -> _Layout:
    gap = GAP + 24 if scenario.put_get_labels else GAP
    queue_w = QUEUE_SIZE * QUEUE_CELL + 12
    stage_w = SLOT[0] + 24
    widths = [SOURCE_W, queue_w]
    for _ in scenario.stages:
        widths += [stage_w, queue_w]
    widths.append(FOREGROUND_W)
    total = sum(widths) + gap * (len(widths) - 1)
    x = (WIDTH - total) / 2
    centers = []
    for w in widths:
        centers.append(x + w / 2)
        x += w + gap
    rows = max(s.concurrency for s in scenario.stages)
    top = 92
    height = top + rows * SLOT_GAP + 52
    mid = top + rows * SLOT_GAP / 2
    slot_y = [
        [mid + (i - (s.concurrency - 1) / 2) * SLOT_GAP for i in range(s.concurrency)]
        for s in scenario.stages
    ]
    return _Layout(
        height=height,
        mid=mid,
        source_x=centers[0],
        queue_x=centers[1::2],
        stage_x=centers[2:-1:2],
        foreground_x=centers[-1],
        slot_y=slot_y,
    )


# -------------------------------------------------------------- simulation
@dataclass
class _Item:
    color: str
    pos: Point
    prev: Point
    via: Point | None = None
    t_move: float = -1e9
    size: int = 1  # Number of items, for a batch

    def move(self, pos: Point, t: float, via: Point | None = None) -> None:
        self.prev = self.at(t)
        self.pos, self.via, self.t_move = pos, via, t

    def at(self, t: float, target: Point | None = None) -> Point:
        return _route(self.prev, target or self.pos, self.via, (t - self.t_move) / MOVE)

    def place(self, pos: Point) -> None:
        """Put the item at ``pos`` without a transition."""
        self.pos = self.prev = pos
        self.via, self.t_move = None, -1e9


@dataclass
class _Task:
    item: _Item
    start: float
    seq: int = 0  # Order in which tasks took their items


@dataclass
class _Pipeline:
    scenario: Scenario
    layout: _Layout
    slots: list[list[_Task | None]] = field(init=False)
    queues: list[list[_Item]] = field(init=False)
    pending: _Item | None = None  # The item the source is waiting to put
    foreground: _Task | None = None
    # When each idle slot became idle, and the order of the task it last ran.
    idle: list[list[tuple[float, int]]] = field(init=False)
    seq: int = 0
    # Items collected so far by each aggregate stage.
    batches: list[list[_Item]] = field(init=False)

    def __post_init__(self) -> None:
        self.slots = [[None] * s.tasks for s in self.scenario.stages]
        self.queues = [[] for _ in range(len(self.scenario.stages) + 1)]
        self.idle = [
            [(-math.inf, i) for i in range(s.tasks)] for s in self.scenario.stages
        ]
        self.batches = [[] for _ in self.scenario.stages]

    def step(self, t: float) -> None:
        self._consume(t)
        for index in reversed(range(len(self.scenario.stages))):
            self._advance(index, t)
        self._produce(t)
        self._settle(t)

    def _consume(self, t: float) -> None:
        if self.foreground and t - self.foreground.start >= self.scenario.foreground:
            self.foreground = None
        if self.foreground is None and self.queues[-1]:
            item = self.queues[-1].pop(0)
            item.move(self.layout.foreground_point(0.0), t)
            self.foreground = _Task(item, t)

    def _aggregate(self, index: int, t: float) -> None:
        """Collect items as they arrive, then put the batch when it is full."""
        size = self.scenario.stages[index].aggregate
        out, src, batch = (
            self.queues[index + 1],
            self.queues[index],
            self.batches[index],
        )
        while True:
            if len(batch) == size:
                if len(out) >= QUEUE_SIZE:
                    return  # Wait to put the batch
                center = self.layout.tray_point(index, 0, 1)
                item = _Item(DONES[index], center, center, size=size)
                item.move(
                    self.layout.queue_cell(index + 1, len(out)),
                    t,
                    via=self.layout.stage_exit(index),
                )
                out.append(item)
                batch.clear()
            if not src:
                return
            item = src.pop(0)
            item.move(
                self.layout.tray_point(index, len(batch), size),
                t,
                via=self.layout.stage_entry(index),
            )
            batch.append(item)

    def _advance(self, index: int, t: float) -> None:
        stage = self.scenario.stages[index]
        if stage.aggregate:
            self._aggregate(index, t)
            return
        out, src, slots = self.queues[index + 1], self.queues[index], self.slots[index]
        # Finished tasks put their results in the order they took their items,
        # so no task waits indefinitely while others take its turn.
        finished = [
            (task.seq, i, task.item)
            for i, task in enumerate(slots)
            if task and t - task.start >= stage.duration
        ]
        for seq, i, item in sorted(finished, key=lambda entry: entry[:2]):
            if len(out) >= QUEUE_SIZE:
                break
            item.color = DONES[index]
            item.place(self.layout.slot_point(index, i, 1.0))
            item.move(
                self.layout.queue_cell(index + 1, len(out)),
                t,
                via=self.layout.stage_exit(index),
            )
            out.append(item)
            slots[i] = None
            self.idle[index][i] = (t, seq)
        # Idle tasks take the next item in the order they became idle.
        waiting = sorted(
            (self.idle[index][i], i) for i, task in enumerate(slots) if task is None
        )
        for _, i in waiting:
            if not src:
                break
            item = src.pop(0)
            item.move(
                self.layout.slot_point(index, i, 0.0),
                t,
                via=self.layout.stage_entry(index),
            )
            slots[i] = _Task(item, t, self.seq)
            self.seq += 1

    def _produce(self, t: float) -> None:
        if self.pending is None:
            start = self.layout.source_point()
            self.pending = _Item(RAW, start, start)
        if len(self.queues[0]) < QUEUE_SIZE:
            self.pending.move(self.layout.queue_cell(0, len(self.queues[0])), t)
            self.queues[0].append(self.pending)
            self.pending = None

    def _settle(self, t: float) -> None:
        for q, queue in enumerate(self.queues):
            for k, item in enumerate(queue):
                cell = self.layout.queue_cell(q, k)
                if item.pos != cell:
                    item.move(cell, t)

    def signature(self, t: float) -> tuple[object, ...]:
        """State that determines the future, with times relative to ``t``."""
        tasks = tuple(
            tuple(
                None if task is None else (round(t - task.start, 3), task.item.color)
                for task in row
            )
            for row in self.slots
        )
        # The relative order of the tasks and idle slots decides who goes next.
        order = tuple(
            tuple(
                sorted(range(len(row)), key=lambda i, r=row, d=idle: _rank(r[i], d[i]))
            )
            for row, idle in zip(self.slots, self.idle)
        )
        queues = tuple(
            tuple((item.color, item.size) for item in q) for q in self.queues
        )
        fg = None if self.foreground is None else round(t - self.foreground.start, 3)
        batches = tuple(len(batch) for batch in self.batches)
        return (tasks, order, queues, fg, batches)


def _rank(task: _Task | None, idle: tuple[float, int]) -> tuple[int, float, int]:
    """Sort key: running tasks by the order they started, then idle slots."""
    if task is None:
        return (1, *idle)
    return (0, 0.0, task.seq)


# ----------------------------------------------------------------- drawing
def _label(ax: Axes, x: float, y: float, title: str, detail: str | None) -> None:
    ax.text(x, y, title, ha="center", va="center", fontsize=14, **FONT)
    if detail:
        ax.text(
            x,
            y + 22,
            detail,
            ha="center",
            va="center",
            fontsize=12,
            color=MUTED,
            family="DejaVu Sans",
        )


def _wait(ax: Axes, x: float, y: float, text: str, color: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=11,
        color=color,
        family="DejaVu Sans",
        style="italic",
    )


def _draw_static(ax: Axes, scenario: Scenario, lay: _Layout) -> None:
    labels = scenario.put_get_labels
    top = 30
    _label(ax, lay.source_x, top, "Source", None)
    _box(ax, (lay.source_x, lay.mid), (SOURCE_W, SLOT[1]), None, edge=INK)
    for q, x in enumerate(lay.queue_x):
        _label(ax, x, top, "Queue", None)
        w = QUEUE_SIZE * QUEUE_CELL + 12
        _box(ax, (x, lay.mid), (w, QUEUE_H), None, edge=INK)
        for k in range(1, QUEUE_SIZE):
            cx = x - w / 2 + 6 + k * QUEUE_CELL
            ax.plot(
                [cx, cx],
                [lay.mid - QUEUE_H / 2 + 6, lay.mid + QUEUE_H / 2 - 6],
                color=IDLE,
                lw=1.0,
            )
        left = lay.source_x + SOURCE_W / 2 if q == 0 else lay.stage_exit(q - 1)[0]
        _arrow(
            ax, (left + 2, lay.mid), (x - w / 2 - 2, lay.mid), "put" if labels else None
        )
        right = (
            lay.stage_entry(q)[0]
            if q < len(scenario.stages)
            else lay.foreground_x - FOREGROUND_W / 2
        )
        _arrow(
            ax,
            (x + w / 2 + 2, lay.mid),
            (right - 2, lay.mid),
            "get" if labels else None,
        )
    for s, stage in enumerate(scenario.stages):
        x = lay.stage_x[s]
        ys = lay.slot_y[s]
        y0, y1 = ys[0] - SLOT[1] / 2 - 10, ys[-1] + SLOT[1] / 2 + 10
        _frame(ax, x - SLOT[0] / 2 - 12, y0, SLOT[0] + 24, y1 - y0)
        if stage.aggregate:
            detail = f"batch of {stage.aggregate}"
        else:
            detail = f"{stage.duration:g} ms"
            if stage.concurrency > 1:
                detail += f" ×{stage.concurrency}"
        _label(ax, x, top, stage.name, detail)
    _label(ax, lay.foreground_x, top, "Foreground", f"{scenario.foreground:g} ms")


def _draw_dynamic(ax: Axes, pipeline: _Pipeline, t: float) -> None:
    sc, lay = pipeline.scenario, pipeline.layout
    below = SLOT[1] / 2 + 16
    # Source: always has the next item ready.
    _wait(ax, lay.source_x, lay.mid + below, "put wait", PUT_WAIT)
    for k in (2, 1):
        _dot(ax, (lay.source_x - SOURCE_W / 2 + 16 + (2 - k) * 16, lay.mid), RAW)
    for s, stage in enumerate(sc.stages):
        if stage.aggregate:
            full = len(pipeline.batches[s]) == stage.aggregate
            _draw_tray(ax, lay, s, stage.aggregate, PUT_WAIT if full else None)
            text, color = ("put wait", PUT_WAIT) if full else ("get wait", MUTED)
            # Below the dashed stage frame, which the label would otherwise cross.
            _wait(ax, lay.stage_x[s], lay.slot_y[s][0] + below + 10, text, color)
        for i, task in enumerate(pipeline.slots[s]):
            y = lay.slot_y[s][i]
            x = lay.stage_x[s]
            if task is None:
                _box(ax, (x, y), SLOT, None)
                _wait(ax, x, y, "get wait", MUTED)
                continue
            f = min((t - task.start) / stage.duration, 1.0)
            done = f >= 1.0
            _box(
                ax,
                (x, y),
                SLOT,
                None if done else FILLS[s],
                edge=PUT_WAIT if done else None,
            )
            if done:
                _wait(ax, x - 12, y, "put wait", PUT_WAIT)
    fg_task = pipeline.foreground
    _box(
        ax,
        (lay.foreground_x, lay.mid),
        (FOREGROUND_W, SLOT[1]),
        FOREGROUND_FILL if fg_task else None,
        edge=INK,
    )
    if fg_task is None:
        _wait(ax, lay.foreground_x, lay.mid, "get wait", MUTED)
    # Queues: green when the next item is available, red when empty.
    width = QUEUE_SIZE * QUEUE_CELL + 12
    for q, queue in enumerate(pipeline.queues):
        x = lay.queue_x[q]
        color = QUEUE_READY if queue else QUEUE_EMPTY
        _box(ax, (x, lay.mid), (width, QUEUE_H), color)
        for k in range(1, QUEUE_SIZE):
            cx = x - width / 2 + 6 + k * QUEUE_CELL
            y0, y1 = lay.mid - QUEUE_H / 2 + 6, lay.mid + QUEUE_H / 2 - 6
            ax.plot([cx, cx], [y0, y1], color="white", lw=1.0)
        if not queue:
            _wait(ax, x, lay.mid + below, "empty", QUEUE_EMPTY)
    # Items, drawn last so they sit on top of the boxes.
    for s, stage in enumerate(sc.stages):
        for i, task in enumerate(pipeline.slots[s]):
            if task is None:
                continue
            f = min((t - task.start) / stage.duration, 1.0)
            pos = lay.slot_point(s, i, f)
            if t - task.item.t_move < MOVE:
                pos = task.item.at(t, target=pos)
            _dot(ax, pos, DONES[s] if f >= 1.0 else task.item.color)
    for batch in pipeline.batches:
        for item in batch:
            _dot(ax, item.at(t), item.color)
    for queue in pipeline.queues:
        for item in queue:
            _draw_item(ax, item.at(t), item.color, item.size)
    if fg_task:
        f = min((t - fg_task.start) / sc.foreground, 1.0)
        pos = lay.foreground_point(f)
        if t - fg_task.item.t_move < MOVE:
            pos = fg_task.item.at(t, target=pos)
        _draw_item(ax, pos, fg_task.item.color, fg_task.item.size)
    if pipeline.pending:
        _dot(ax, pipeline.pending.at(t), RAW)


def _draw_tray(ax: Axes, lay: _Layout, stage: int, size: int, edge: str | None) -> None:
    """Draw an aggregate stage: a box with a place for each item of the batch."""
    _box(ax, (lay.stage_x[stage], lay.slot_y[stage][0]), SLOT, None, edge=edge)
    for k in range(size):
        ax.add_patch(
            Circle(
                lay.tray_point(stage, k, size), 6.5, fc="none", ec=IDLE, lw=1.0, ls=":"
            )
        )


def _render(
    scenario: Scenario, lay: _Layout, pipeline: _Pipeline | None, t: float
) -> Image.Image:
    fig = plt.figure(figsize=(WIDTH / 100, lay.height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(lay.height, 0)
    ax.axis("off")
    _draw_static(ax, scenario, lay)
    if pipeline is not None:
        _draw_dynamic(ax, pipeline, t)
    else:
        for s, stage in enumerate(scenario.stages):
            if stage.aggregate:
                _draw_tray(ax, lay, s, stage.aggregate, None)
                continue
            for y in lay.slot_y[s]:
                _box(ax, (lay.stage_x[s], y), SLOT, None)
        _box(ax, (lay.foreground_x, lay.mid), (FOREGROUND_W, SLOT[1]), None, edge=INK)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor="white", format="png")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    out_height = round(lay.height * OUT_WIDTH / WIDTH)
    return image.resize((OUT_WIDTH, out_height), Image.Resampling.LANCZOS)


def _render_analysis_pipeline() -> Image.Image:
    """Draw the pipeline of the performance analysis example."""
    # (title, detail, number of tasks shown, batch size of an aggregation)
    elements = [
        ("Source", None, 0, 0),
        ("Aggregate", "batch of 8", 1, 8),
        ("Download", "×12", 12, 0),
        ("Disaggregate", None, 1, 0),
        ("Preprocess", "×12", 12, 0),
        ("Aggregate", "batch of 4", 1, 4),
        ("Collate", None, 1, 0),
        ("GPU transfer", None, 1, 0),
        ("Sink", None, 0, 0),
    ]
    slot, row_gap, gap, end_w = (96, 30), 40, 36, 96
    widths = [end_w if tasks == 0 else slot[0] + 24 for _, _, tasks, _ in elements]
    total = sum(widths) + gap * (len(widths) - 1)
    height, mid = 290, 182
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    x = (WIDTH - total) / 2
    previous_right = None
    for (title, detail, tasks, batch), w in zip(elements, widths):
        cx = x + w / 2
        _label(ax, cx, 30, title, detail)
        if previous_right is not None:
            _arrow(ax, (previous_right + 2, mid), (x - 2, mid))
        if tasks == 0:
            _box(ax, (cx, mid), (end_w, SLOT[1]), None, edge=INK)
        elif tasks == 1:
            _frame(ax, x, mid - slot[1] / 2 - 10, w, slot[1] + 20)
            _box(ax, (cx, mid), slot, None)
            spacing = min(14.0, 77.0 / max(batch - 1, 1))
            for k in range(batch):
                pos = (cx + (k - (batch - 1) / 2) * spacing, mid)
                ax.add_patch(Circle(pos, 4.5, fc="none", ec=MUTED, lw=1.0))
        else:
            rows = [-1.5, -0.5, 0.5, 1.5]
            top, bottom = mid + rows[0] * row_gap, mid + rows[-1] * row_gap
            _frame(ax, x, top - slot[1] / 2 - 10, w, bottom - top + slot[1] + 20)
            for row, text in zip(rows, ("Task 1", "Task 2", None, f"Task {tasks}")):
                y = mid + row * row_gap
                if text is None:
                    for dy in (-7, 0, 7):
                        ax.add_patch(Circle((cx, y + dy), 1.8, fc=MUTED, ec="none"))
                    continue
                _box(ax, (cx, y), slot, None)
                ax.text(
                    cx,
                    y,
                    text,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=MUTED,
                    family="DejaVu Sans",
                )
        previous_right = x + w
        x += w + gap
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor="white", format="png")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    out_height = round(height * OUT_WIDTH / WIDTH)
    return image.resize((OUT_WIDTH, out_height), Image.Resampling.LANCZOS)


# --------------------------------------------------------------- straggler
@dataclass(frozen=True)
class Training:
    """Distributed training where each rank has its own data loader.

    Every loader has the same speed, slightly slower than the training step,
    but some batches take a little longer on some ranks (``delays``).
    """

    loader: float  # Time a loader takes per batch, on every rank
    delays: tuple[Mapping[int, float], ...]  # Extra time of a rank's batch
    forward: float
    backward: float
    all_reduce: float
    update: float
    shown: tuple[tuple[int, int], ...]  # Ranges of training steps to show


STRAGGLER = Training(
    loader=32,
    delays=(
        {0: 2, 2: 3, 3: 1},
        {1: 4, 2: 1, 3: 2},
        {0: 10, 1: 10, 2: 9, 3: 10, 7: 12, 11: 12, 16: 12, 22: 12},
        {0: 3, 1: 1, 3: 2},
    ),
    forward=8,
    backward=12,
    all_reduce=4,
    update=4,
    shown=((0, 4), (29, 35)),
)
GAP_HOLD_MS = 900  # How long the note of a jump in the steps is shown
FADE_MS = 300  # Duration of the fade into and out of the note
LOOP_HOLD_MS = 1500  # Pause, in wall-clock time, before the loop restarts

S_ROW = 66
S_TOP = 112
S_CELL = (118, 40)
S_REDUCE = (176, 40)
S_X = {
    "rank": 78,
    "loader": 238,
    "queue": 386,
    "forward": 530,
    "backward": 692,
    "reduce": 890,
    "update": 1100,
}
COLUMNS = ("loader", "queue", "forward", "backward", "reduce", "update")


def _column_width(column: str) -> float:
    if column == "queue":
        return QUEUE_SIZE * QUEUE_CELL + 12
    if column == "reduce":
        return S_REDUCE[0] + 24
    return S_CELL[0]


@dataclass
class _Rank:
    phase: str = "get"  # get, forward, backward, barrier, reduce, update
    start: float = 0.0
    item: _Item | None = None
    loading: float = 0.0  # When the loader started the current batch
    loaded: int = 0  # Number of batches the loader has finished
    queue: list[_Item] = field(default_factory=list)
    ready: _Item | None = None  # A batch the loader is waiting to put
    done: int = 0  # Number of completed training steps


@dataclass
class _Cluster:
    training: Training
    ranks: list[_Rank] = field(init=False)
    reduce_start: float | None = None

    def __post_init__(self) -> None:
        self.ranks = [_Rank() for _ in self.training.delays]

    def y(self, rank: int) -> float:
        return S_TOP + rank * S_ROW

    def cell_point(self, column: str, rank: int, f: float) -> Point:
        width = S_REDUCE[0] if column == "reduce" else S_CELL[0]
        inset = width / 2 - 16
        x = S_X[column]
        return _lerp((x - inset, self.y(rank)), (x + inset, self.y(rank)), f)

    def queue_cell(self, rank: int, k: int) -> Point:
        x = S_X["queue"] + (QUEUE_SIZE - 1) / 2 * QUEUE_CELL - k * QUEUE_CELL
        return (x, self.y(rank))

    def load_time(self, r: int, k: int) -> float:
        return self.training.loader + self.training.delays[r].get(k, 0.0)

    def completed(self) -> int:
        """Number of training steps that every rank has completed."""
        return min(rank.done for rank in self.ranks)

    def step(self, t: float) -> None:
        tr = self.training
        if self.reduce_start is not None and t - self.reduce_start >= tr.all_reduce:
            self.reduce_start = None
            for r, rank in enumerate(self.ranks):
                assert rank.item is not None
                rank.item.place(self.cell_point("reduce", r, 1.0))
                rank.item.move(self.cell_point("update", r, 0.0), t)
                rank.phase, rank.start = "update", t
        for r, rank in enumerate(self.ranks):
            self._train(r, rank, t)
        if self.reduce_start is None and all(x.phase == "barrier" for x in self.ranks):
            self.reduce_start = t
            for rank in self.ranks:
                rank.phase, rank.start = "reduce", t
        for r, rank in enumerate(self.ranks):
            self._load(r, rank, t)

    def _train(self, r: int, rank: _Rank, t: float) -> None:
        tr = self.training
        if rank.phase == "update" and t - rank.start >= tr.update:
            rank.phase, rank.item = "get", None
            rank.done += 1
        if rank.phase == "get" and rank.queue:
            rank.item = rank.queue.pop(0)
            rank.item.move(self.cell_point("forward", r, 0.0), t)
            rank.phase, rank.start = "forward", t
            for k, item in enumerate(rank.queue):
                item.move(self.queue_cell(r, k), t)
        elif rank.phase == "forward" and t - rank.start >= tr.forward:
            assert rank.item is not None
            rank.item.place(self.cell_point("forward", r, 1.0))
            rank.item.move(self.cell_point("backward", r, 0.0), t)
            rank.phase, rank.start = "backward", t
        elif rank.phase == "backward" and t - rank.start >= tr.backward:
            assert rank.item is not None
            rank.item.place(self.cell_point("backward", r, 1.0))
            rank.item.move(self.cell_point("reduce", r, 0.0), t)
            rank.phase, rank.start = "barrier", t

    def _load(self, r: int, rank: _Rank, t: float) -> None:
        if rank.ready is None and t - rank.loading >= self.load_time(r, rank.loaded):
            start = self.cell_point("loader", r, 1.0)
            rank.ready = _Item(DONES[0], start, start)
            rank.loaded += 1
        if rank.ready is not None and len(rank.queue) < QUEUE_SIZE:
            rank.ready.move(self.queue_cell(r, len(rank.queue)), t)
            rank.queue.append(rank.ready)
            rank.ready, rank.loading = None, t


def _straggler_static(ax: Axes, tr: Training) -> None:
    top = 34
    titles = {
        "loader": ("Data loader", f"{tr.loader:g} ms"),
        "queue": ("Queue", None),
        "forward": ("Forward", f"{tr.forward:g} ms"),
        "backward": ("Backward", f"{tr.backward:g} ms"),
        "reduce": ("All-reduce (NCCL)", f"{tr.all_reduce:g} ms, all ranks"),
        "update": ("Update", f"{tr.update:g} ms"),
    }
    for key, (title, detail) in titles.items():
        _label(ax, S_X[key], top, title, detail)
    n = len(tr.delays)
    y0 = S_TOP - S_REDUCE[1] / 2 - 10
    y1 = S_TOP + (n - 1) * S_ROW + S_REDUCE[1] / 2 + 10
    _frame(ax, S_X["reduce"] - S_REDUCE[0] / 2 - 12, y0, S_REDUCE[0] + 24, y1 - y0)
    for r in range(n):
        y = S_TOP + r * S_ROW
        ax.text(
            S_X["rank"],
            y - 4,
            f"Rank {r}",
            ha="center",
            va="center",
            fontsize=14,
            **FONT,
        )
        for a, b in zip(COLUMNS, COLUMNS[1:]):
            left = S_X[a] + _column_width(a) / 2 + 2
            right = S_X[b] - _column_width(b) / 2 - 2
            _arrow(ax, (left, y), (right, y))
        for col in COLUMNS:
            size = (_column_width(col), QUEUE_H) if col == "queue" else S_CELL
            _box(ax, (S_X[col], y), S_REDUCE if col == "reduce" else size, None)


def _straggler_dynamic(ax: Axes, cl: _Cluster, t: float, step: int) -> None:
    tr = cl.training
    ax.text(
        S_X["rank"],
        34,
        f"Step {step}",
        ha="center",
        va="center",
        fontsize=24,
        weight="bold",
        **FONT,
    )
    for r, rank in enumerate(cl.ranks):
        if rank.ready is None and tr.delays[r].get(rank.loaded, 0.0) > 5:
            _wait(ax, S_X["rank"], cl.y(r) + 20, "slow start", QUEUE_EMPTY)
    if cl.reduce_start is not None:
        # Flash the frame around the all-reduce while the ranks synchronize.
        top = cl.y(0) - S_REDUCE[1] / 2 - 10
        bottom = cl.y(len(cl.ranks) - 1) + S_REDUCE[1] / 2 + 10
        ax.add_patch(
            FancyBboxPatch(
                (S_X["reduce"] - S_REDUCE[0] / 2 - 12, top),
                S_REDUCE[0] + 24,
                bottom - top,
                boxstyle="round,pad=0,rounding_size=12",
                fc=FILLS[3] + "33",
                ec=FILLS[3],
                lw=3.0,
            )
        )
    qw = _column_width("queue")
    for r, rank in enumerate(cl.ranks):
        y = cl.y(r)
        loading = rank.ready is None
        edge = None if loading else PUT_WAIT
        _box(ax, (S_X["loader"], y), S_CELL, FILLS[0] if loading else None, edge=edge)
        if not loading:
            _wait(ax, S_X["loader"] - 12, y, "put wait", PUT_WAIT)
        color = QUEUE_READY if rank.queue else QUEUE_EMPTY
        _box(ax, (S_X["queue"], y), (qw, QUEUE_H), color)
        x = S_X["queue"]
        ax.plot([x, x], [y - QUEUE_H / 2 + 6, y + QUEUE_H / 2 - 6], color="white", lw=1)
        for col, fill in (
            ("forward", FILLS[1]),
            ("backward", FILLS[2]),
            ("update", FOREGROUND_FILL),
        ):
            _box(ax, (S_X[col], y), S_CELL, fill if rank.phase == col else None)
        if rank.phase == "get":
            _wait(ax, S_X["forward"], y, "get wait", QUEUE_EMPTY)
        waiting = rank.phase == "barrier"
        fill = FILLS[3] if rank.phase == "reduce" else None
        _box(ax, (S_X["reduce"], y), S_REDUCE, fill, edge=PUT_WAIT if waiting else None)
    durations = {
        "forward": tr.forward,
        "backward": tr.backward,
        "reduce": tr.all_reduce,
        "update": tr.update,
    }
    for r, rank in enumerate(cl.ranks):
        if rank.item is not None and rank.phase != "get":
            if rank.phase == "barrier":
                pos = cl.cell_point("reduce", r, 0.0)
            else:
                f = min((t - rank.start) / durations[rank.phase], 1.0)
                pos = cl.cell_point(rank.phase, r, f)
            if t - rank.item.t_move < MOVE:
                pos = rank.item.at(t, target=pos)
            _dot(ax, pos, rank.item.color)
        for item in rank.queue:
            _dot(ax, item.at(t), item.color)
        if rank.ready is not None:
            _dot(ax, cl.cell_point("loader", r, 1.0), DONES[0])
        else:
            f = min((t - rank.loading) / cl.load_time(r, rank.loaded), 1.0)
            _dot(ax, cl.cell_point("loader", r, f), RAW)


def _straggler_frame(
    cl: _Cluster, t: float, step: int, height: float, note: str | None = None
) -> Image.Image:
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    _straggler_static(ax, cl.training)
    if not note:
        _straggler_dynamic(ax, cl, t, step)
    else:
        box = {"fc": "white", "ec": INK, "lw": 1.5, "boxstyle": "round,pad=0.6"}
        ax.text(
            WIDTH / 2,
            height / 2,
            note,
            ha="center",
            va="center",
            fontsize=20,
            weight="bold",
            bbox=box,
            **FONT,
        )
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor="white", format="png")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    out_height = round(height * OUT_WIDTH / WIDTH)
    return image.resize((OUT_WIDTH, out_height), Image.Resampling.LANCZOS)


def _run_until(cl: _Cluster, t: float, steps: int) -> float:
    """Advance the simulation until every rank has completed ``steps`` steps."""
    while cl.completed() < steps:
        cl.step(t)
        t += STEP
    return t


def _fade(a: Image.Image, b: Image.Image) -> list[Image.Image]:
    num = round(FADE_MS / FRAME_MS)
    return [Image.blend(a, b, (k + 1) / (num + 1)) for k in range(num)]


def _straggler_frames(tr: Training) -> list[Image.Image]:
    """Render the shown ranges of steps of one epoch, from a cold start.

    Between two ranges, the animation pauses, fades into a note saying how many
    steps were skipped, and fades out of it into the next range.
    """
    height = S_TOP + (len(tr.delays) - 1) * S_ROW + 52
    cluster = _Cluster(tr)
    t = 0.0
    frames: list[Image.Image] = []
    note: Image.Image | None = None
    for i, (first, last) in enumerate(tr.shown):
        t = _run_until(cluster, t, first)
        start, end = t, _run_until(copy.deepcopy(cluster), t, last)
        num_frames = round((end - start) * WALL_PER_MS / FRAME_MS)
        segment = []
        for k in range(num_frames):
            target = start + k * (end - start) / num_frames
            while t < target - STEP / 2:
                cluster.step(t)
                t += STEP
            step = min(cluster.completed() + 1, last)
            segment.append(_straggler_frame(cluster, t, step, height))
        if note is not None:
            frames.extend(_fade(note, segment[0]))
        frames.extend(segment)
        frames.extend([segment[-1]] * round(GAP_HOLD_MS / 2 / FRAME_MS))
        if i + 1 < len(tr.shown):
            text = f"{tr.shown[i + 1][0] - last} steps later"
            note = _straggler_frame(cluster, t, last, height, text)
            frames.extend(_fade(segment[-1], note))
            frames.extend([note] * round(GAP_HOLD_MS / FRAME_MS))
    frames.extend([frames[-1]] * round((LOOP_HOLD_MS - GAP_HOLD_MS / 2) / FRAME_MS))
    logger.info("Straggler: %d frames", len(frames))
    return frames


# ----------------------------------------------------------------- output
def _period(scenario: Scenario, lay: _Layout) -> float:
    """Find the period of the simulated steady state."""
    pipeline = _Pipeline(scenario, lay)
    seen: dict[tuple[object, ...], float] = {}
    t = 0.0
    while t < WARMUP + 2000:
        pipeline.step(t)
        if t >= WARMUP:
            sig = pipeline.signature(t)
            if sig in seen:
                return round(t - seen[sig], 6)
            seen[sig] = t
        t += STEP
    raise RuntimeError("The simulated pipeline did not reach a periodic state")


def _frames(scenario: Scenario) -> list[Image.Image]:
    lay = _layout(scenario)
    period = _period(scenario, lay)
    loop = period * max(1, math.ceil(MIN_LOOP_MS / (period * WALL_PER_MS)))
    sim_per_frame = FRAME_MS / WALL_PER_MS
    num_frames = round(loop / sim_per_frame)
    pipeline = _Pipeline(scenario, lay)
    frames = []
    t = 0.0
    for k in range(num_frames):
        target = WARMUP + k * loop / num_frames
        while t < target - STEP / 2:
            pipeline.step(t)
            t += STEP
        frames.append(_render(scenario, lay, pipeline, t))
    logger.info("Period %g ms, loop %g ms, %d frames", period, loop, num_frames)
    return frames


def _save_gif(frames: list[Image.Image], path: Path, samples: int = 8) -> None:
    """Save the frames as a GIF, with a palette built from ``samples`` frames."""
    sample = frames[:: max(1, len(frames) // samples)]
    width, height = sample[0].size
    sheet = Image.new("RGB", (width, height * len(sample)))
    for i, frame in enumerate(sample):
        sheet.paste(frame, (0, height * i))
    palette = sheet.quantize(colors=NUM_COLORS, method=Image.Quantize.FASTOCTREE)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
        disposal=1,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="Directory to write the GIF and PNG files.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    out = Path(_parse_args().output_dir)
    for name, scenario in SCENARIOS.items():
        _save_gif(_frames(scenario), out / f"{name}.gif")
        logger.info("Wrote %s", out / f"{name}.gif")
    for name, base in STRUCTURES.items():
        scenario = SCENARIOS[base]
        scenario = Scenario(scenario.stages, scenario.foreground, put_get_labels=True)
        _render(scenario, _layout(scenario), None, 0.0).save(out / f"{name}.png")
        logger.info("Wrote %s", out / f"{name}.png")
    _render_analysis_pipeline().save(out / "queue_analysis_pipeline.png")
    # Sample enough frames for the palette to include the colors of the fades.
    _save_gif(_straggler_frames(STRAGGLER), out / "straggler.gif", samples=64)
    logger.info("Wrote %s", out / "straggler.gif")
    logger.info("Wrote %s", out / "queue_analysis_pipeline.png")


if __name__ == "__main__":
    main()
