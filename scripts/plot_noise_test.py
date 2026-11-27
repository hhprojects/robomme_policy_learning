"""Plots for the camera-noise test.

  python scripts/plot_noise_test.py <noise_test_dir>
Writes noise.png (saving against threshold, per noise level) and memory.png (memory quality
against saving, with today's memory as a dashed line).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHADES = {0: 1.0, 2: 0.75, 4: 0.5, 8: 0.3}
COLORS = {"codec": "#1D5FA8", "pixel": "#C05621"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.dir / "summary.csv")))
    for r in rows:
        for k in ("noise", "threshold", "skip_share", "p95_err", "mem_err", "mem_event_dist", "mem_dup_slots"):
            r[k] = float(r[k])
    none = next(r for r in rows if r["method"] == "none")
    noises = sorted({r["noise"] for r in rows if r["method"] != "none"})

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, m in zip(axes, ("codec", "pixel")):
        for nz in noises:
            rs = [r for r in rows if r["method"] == m and r["noise"] == nz]
            ax.plot([r["threshold"] for r in rs], [100 * r["skip_share"] for r in rs], "o-", lw=2,
                    color=COLORS[m], alpha=SHADES.get(nz, 0.5), label=f"noise {nz:g}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Threshold")
        ax.set_title(f"{m} gate: frames skipped, by camera noise")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Frames skipped (%)")
    fig.tight_layout()
    fig.savefig(args.dir / "noise.png", dpi=120)

    metrics = [("mem_err", "Past moment vs closest memory frame\n(grey levels, lower = better)"),
               ("mem_dup_slots", "Repeated memory slots out of 32\n(lower = better)"),
               ("mem_event_dist", "Frames from grip/release to nearest memory frame\n(lower = better)")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (k, label) in zip(axes, metrics):
        for m in ("codec", "pixel"):
            for nz in (0, 4):
                rs = [r for r in rows if r["method"] == m and r["noise"] == nz]
                ax.plot([100 * r["skip_share"] for r in rs], [r[k] for r in rs], "o-" if nz == 0 else "s--",
                        color=COLORS[m], alpha=SHADES[nz], lw=2, label=f"{m}, noise {nz:g}")
                if nz == 0:
                    for r in rs:
                        ax.annotate(f"{r['threshold']:g}", (100 * r["skip_share"], r[k]), textcoords="offset points",
                                    xytext=(4, 4), fontsize=8, color=COLORS[m])
        ax.axhline(none[k], color="k", ls=":", lw=1.5, label="today (no gate)")
        ax.set_xlabel("Frames skipped (%)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle("What the gate does to the 32-frame memory FrameSamp builds (averaged over every policy step)")
    fig.tight_layout()
    fig.savefig(args.dir / "memory.png", dpi=120)
    print("wrote noise.png and memory.png")


if __name__ == "__main__":
    main()
