"""Plots for the gate test: saving against threshold, and saving against how stale stand-in frames get.

  python scripts/plot_gate_test.py <gate_test_dir>
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"codec": "#1D5FA8", "pixel": "#C05621"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_dir", type=Path)
    args = ap.parse_args()
    summary = list(csv.DictReader(open(args.gate_dir / "summary.csv")))
    sweep = list(csv.DictReader(open(args.gate_dir / "sweep.csv")))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for m, c in COLORS.items():
        rs = [r for r in summary if r["method"] == m]
        thr = [float(r["threshold"]) for r in rs]
        skip = [100 * float(r["skip_share"]) for r in rs]
        p95 = [float(r["p95_err"]) for r in rs]
        a1.plot(thr, skip, "o-", color=c, label=m, lw=2)
        a1.fill_between(thr, [100 * float(r["skip_min_task"]) for r in rs],
                        [100 * float(r["skip_max_task"]) for r in rs], color=c, alpha=0.12)
        a2.plot(skip, p95, "o-", color=c, label=m, lw=2)
        for t, x, y in zip(thr, skip, p95):
            a2.annotate(f"{t:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9, color=c)
    a1.set_xscale("log", base=2)
    a1.set_xlabel("Threshold")
    a1.set_ylabel("Frames skipped (%)")
    a1.set_title("Saving against threshold (band = lowest to highest task)")
    a2.set_xlabel("Frames skipped (%)")
    a2.set_ylabel("Stand-in difference, 95th percentile (grey levels)")
    a2.set_title("Saving against how stale skipped frames get")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(args.gate_dir / "tradeoff.png", dpi=120)

    # Per-task saving for each codec threshold.
    by = defaultdict(list)
    for r in sweep:
        if r["method"] == "codec":
            by[(r["task"], float(r["threshold"]))].append(float(r["skip_share"]))
    tasks = sorted({t for t, _ in by})
    thrs = sorted({th for _, th in by})
    fig, ax = plt.subplots(figsize=(14, 6))
    w = 0.8 / len(thrs)
    for j, th in enumerate(thrs):
        ax.bar(np.arange(len(tasks)) + j * w, [100 * np.mean(by[(t, th)]) for t in tasks], w,
               label=f"codec {th:g}", color=plt.cm.Blues(0.3 + 0.7 * j / len(thrs)))
    ax.set_xticks(np.arange(len(tasks)) + 0.4 - w / 2)
    ax.set_xticklabels(tasks, rotation=40, ha="right")
    ax.set_ylabel("Frames skipped (%)")
    ax.set_title("Codec gate: frames skipped per task, by threshold")
    ax.legend(ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.gate_dir / "by_task.png", dpi=120)
    print("wrote tradeoff.png and by_task.png")


if __name__ == "__main__":
    main()
