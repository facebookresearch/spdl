#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Plot the results of :py:mod:`benchmark_video_training`.

One figure per host (arms are compared within a host only): training
throughput as a percentage of the host's model-only (``synthetic``) rate, the
CPU and the host memory used by the trainer and loader processes, and the GPU
memory, with the standard deviation over runs. Also the first steps' loss of
each arm, and a table per host.

Colors are color-blind safe (Okabe-Ito); each bar is labeled, so the bars do
not rely on color.

.. code-block:: shell

   $ python benchmark_video_training_plot.py \\
         --input "H100=results_h100.jsonl" --input "MI300X=results_mi300x.jsonl" \\
         --output plots/
"""

from __future__ import annotations

__all__ = ["config_label", "load", "main", "plot_host", "summarize"]

import argparse
import json
import os
import statistics
from collections import defaultdict
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ARM_LABEL = {
    "synthetic": "no loader\n(model only)",
    "cpu": "CPU decoding",
    "nvdec": "NVDEC",
    "cuda_video_decoders": "CudaVideoDecoders",
    "rocm_video_decoders": "RocmVideoDecoders",
}
# Okabe-Ito colors.
_COLOR = {
    "synthetic": "#999999",
    "cpu": "#E69F00",
    "nvdec": "#0072B2",
    "cuda_video_decoders": "#D55E00",
    "rocm_video_decoders": "#009E73",
}
_METRICS = [
    ("samples_per_s", "samples/s"),
    ("step_time_ms", "step ms"),
    ("data_wait_fraction", "data wait"),
    ("step_with_data_ready_ms", "step with data ready, ms"),
    ("sys.gpu_util_pct", "GPU util %"),
    ("sys.dec_util_pct", "NVDEC util %"),
    ("sys.proc_cpu_pct", "benchmark CPU %"),
    ("sys.trainer_cpu_cores", "trainer cores"),
    ("sys.loader_cpu_cores", "loader cores"),
    ("host_rss_gb", "host memory GB"),
    ("gpu_mem_gb", "GPU memory GB"),
]


def _derived(r: dict[str, Any], key: str) -> float | None:
    """Metrics computed from the recorded ones."""
    if key == "host_rss_gb":
        # Peak RSS of the trainer processes plus that of their loaders.
        t, ld = _get(r, "sys.trainer_rss_max_gb"), _get(r, "sys.loader_rss_max_gb")
        return t + ld if t is not None and ld is not None else None
    if key == "gpu_mem_gb":
        # Peak memory of the most used GPU.
        mb = _get(r, "sys.gpu_mem_max_mb")
        return mb / 1024 if mb is not None else None
    return _get(r, key)


def config_label(cfg: dict[str, Any]) -> str:
    """The arm and the settings that distinguish its configurations."""
    arm = cfg["arm"]
    parts = [_ARM_LABEL[arm].replace("\n", " ")]
    if arm != "synthetic":
        parts.append(f"{cfg['num_decode_threads']} threads")
    if arm in ("cuda_video_decoders", "rocm_video_decoders"):
        if cfg.get("num_lanes"):
            parts.append(f"{cfg['num_lanes']} lanes")
        parts.append(cfg["gpu_decoder_mode"])
        if cfg.get("gpu_select_frames"):
            parts.append("frame selection")
        if cfg.get("gpu_decode_in_subprocess"):
            parts.append("in subprocess")
    if cfg.get("tag"):
        parts.append(cfg["tag"])
    return ", ".join(parts)


def load(path: str) -> list[dict[str, Any]]:
    """Results of one host (a JSON lines file)."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _get(r: dict[str, Any], key: str) -> float | None:
    v: Any = r
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return v if isinstance(v, (int, float)) else None


def summarize(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Mean and standard deviation over the runs of each configuration."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if not r["config"].get("train_on_synthetic"):
            groups[config_label(r["config"])].append(r)
    out = {}
    for label, rs in groups.items():
        entry: dict[str, Any] = {"arm": rs[0]["config"]["arm"], "runs": len(rs)}
        for key, _ in _METRICS:
            vals = [v for r in rs if (v := _derived(r, key)) is not None]
            if vals:
                entry[key] = (statistics.fmean(vals), statistics.pstdev(vals))
        losses = [r["mean_loss"] for r in rs]
        n = min(len(x) for x in losses)
        entry["loss"] = [statistics.fmean(x[i] for x in losses) for i in range(n)]
        out[label] = entry
    order = list(_ARM_LABEL)
    return dict(sorted(out.items(), key=lambda kv: (order.index(kv[1]["arm"]), kv[0])))


def plot_host(host: str, summary: dict[str, dict[str, Any]], out_dir: str) -> None:
    """Write ``throughput_<host>.png`` and ``loss_<host>.png``."""
    labels = list(summary)
    ref = next(
        (e["samples_per_s"][0] for e in summary.values() if e["arm"] == "synthetic"),
        None,
    )
    colors = [_COLOR[e["arm"]] for e in summary.values()]
    fig, axes = plt.subplots(4, 1, figsize=(max(1.6 * len(labels), 6), 15))
    panels = [
        (
            "samples_per_s",
            "training throughput, % of this host's model-only rate"
            if ref
            else "samples/s",
        ),
        (
            "sys.proc_cpu_pct",
            "CPU used by the trainer and loader processes (% of host CPUs)",
        ),
        (
            "host_rss_gb",
            "host memory of the trainer and loader processes (peak RSS, GB)",
        ),
        ("gpu_mem_gb", "GPU memory (peak, most used GPU, GB)"),
    ]
    for ax, (key, title) in zip(axes, panels, strict=True):
        scale = 100 / ref if key == "samples_per_s" and ref else 1.0
        mean = [summary[k].get(key, (0.0, 0.0))[0] * scale for k in labels]
        std = [summary[k].get(key, (0.0, 0.0))[1] * scale for k in labels]
        ax.bar(
            range(len(labels)),
            mean,
            yerr=std,
            capsize=4,
            color=colors,
            edgecolor="black",
            linewidth=0.5,
        )
        for x, k in enumerate(labels):
            text = _fmt(mean[x])
            if key == "samples_per_s":
                text = (
                    f"{mean[x]:.0f}%\n{summary[k][key][0]:,.0f}/s"
                    if ref
                    else f"{mean[x]:,.0f}"
                )
            ax.annotate(
                f"{text}\n(n={summary[k]['runs']})",
                (x, mean[x]),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_xticks(range(len(labels)))
        # One setting per line, so that long configurations do not overlap.
        ax.set_xticklabels([k.replace(", ", "\n") for k in labels], fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.margins(y=0.15)
    fig.suptitle(
        f"{host} host (8 GPUs)\ncompare arms within this host only", fontsize=11
    )
    fig.tight_layout()
    name = host.lower().replace(" ", "_")
    fig.savefig(os.path.join(out_dir, f"throughput_{name}.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    styles = ["-", "--", "-.", ":"]
    for i, (k, e) in enumerate(summary.items()):
        if e["arm"] == "synthetic":
            continue
        c = e["loss"]
        y = [statistics.fmean(c[j : j + 10]) for j in range(len(c) - 9)]
        ax.plot(
            y,
            label=k,
            lw=1,
            color=_COLOR[e["arm"]],
            linestyle=styles[i % len(styles)],
            marker=markers[i % len(markers)],
            markevery=max(len(y) // 8, 1),
            markersize=4,
        )
    ax.set_title(f"{host} host: training loss, first steps (10-step mean)", fontsize=9)
    ax.set_xlabel("step")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"loss_{name}.png"), dpi=120)
    plt.close(fig)


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 1 else f"{v:.3f}"


def _table(host: str, summary: dict[str, dict[str, Any]]) -> str:
    ref = next(
        (e["samples_per_s"][0] for e in summary.values() if e["arm"] == "synthetic"),
        None,
    )
    lines = [
        f"## {host}",
        "",
        "| configuration | runs | % of model-only | "
        + " | ".join(n for _, n in _METRICS)
        + " |",
    ]
    lines.append("|---" * (len(_METRICS) + 3) + "|")
    for k, e in summary.items():
        pct = f"{100 * e['samples_per_s'][0] / ref:.0f}%" if ref else ""
        cells = [
            f"{_fmt(e[m][0])} ± {_fmt(e[m][1])}" if m in e else "" for m, _ in _METRICS
        ]
        lines.append(f"| {k} | {e['runs']} | {pct} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input",
        action="append",
        required=True,
        help="HOST=results.jsonl (repeatable)",
    )
    p.add_argument("--output", required=True, help="Output directory.")
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    for spec in args.input:
        host, _, path = spec.partition("=")
        summary = summarize(load(path))
        plot_host(host, summary, args.output)
        print(_table(host, summary))


if __name__ == "__main__":
    main()
