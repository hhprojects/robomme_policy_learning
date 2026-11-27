"""Plots for Stage 3.1: codec signals over one attempt, and block maps at a few frames.

  python scripts/plot_codec_signals.py <frames.npz> <out_dir>
(out_dir is the folder codec_signals.py wrote signals.npz to.)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLOSED = 0.03  # gripper width below this = holding something


def shade_closed(ax, gripper):
    closed = gripper < CLOSED
    start = None
    for i, c in enumerate(np.append(closed, False)):
        if c and start is None:
            start = i
        elif not c and start is not None:
            ax.axvspan(start, i, color="tab:orange", alpha=0.12, lw=0)
            start = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_file", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    s = np.load(args.out_dir / "signals.npz")
    frames = np.load(args.frames_file)["images"]
    grip, ftype = s["gripper"], s["frame_type"]
    n = len(ftype)
    t = np.arange(n)
    i_frames = np.flatnonzero(ftype == "I")
    events = np.flatnonzero(np.diff((grip < CLOSED).astype(int)) != 0) + 1

    rows = [
        ("Gripper width", grip, "tab:orange"),
        ("Compressed size (KB)", s["frame_bytes"] / 1000, "tab:blue"),
        ("Motion (px, mean)", s["motion"].mean(axis=(1, 2)), "tab:green"),
        ("Residual (mean)", s["residual"].mean(axis=(1, 2)), "tab:red"),
        ("Intra blocks (share)", s["intra"].mean(axis=(1, 2)), "tab:purple"),
        ("Pixel difference (mean)", s["pixdiff"].mean(axis=(1, 2)), "tab:gray"),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 11), sharex=True)
    for ax, (name, y, c) in zip(axes, rows):
        shade_closed(ax, grip)
        ax.plot(t, y, color=c, lw=1)
        for e in events:
            ax.axvline(e, color="k", ls=":", lw=0.8)
        for i in i_frames:
            ax.axvline(i, color="tab:blue", lw=1.5, alpha=0.6)
        ax.set_ylabel(name, fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Frame")
    axes[0].set_title(
        f"{args.frames_file.stem}: codec signals per frame "
        f"(orange = gripper holding, dotted = grip/release, blue lines = I-frames: {i_frames.tolist()})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(args.out_dir / "timeline.png", dpi=120)
    print("wrote", args.out_dir / "timeline.png")

    # Block maps at grip/release moments plus the largest residual spike and a quiet frame.
    res_mean = s["residual"].mean(axis=(1, 2))
    picks = list(events[:3]) + [int(np.argmax(res_mean[1:]) + 1), int(np.argmin(res_mean[1:]) + 1)]
    picks = sorted(set(int(p) for p in picks))
    maps = [("Frame", None), ("Motion", "motion"), ("Residual", "residual"), ("Pixel diff", "pixdiff")]
    fig, axes = plt.subplots(len(picks), len(maps), figsize=(10, 2.6 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, f in enumerate(picks):
        for c, (title, key) in enumerate(maps):
            ax = axes[r, c]
            if key is None:
                ax.imshow(frames[f])
                ax.set_ylabel(f"frame {f} ({ftype[f]})", fontsize=9)
            else:
                im = ax.imshow(s[key][f], cmap="magma", interpolation="nearest")
                fig.colorbar(im, ax=ax, fraction=0.046)
            if r == 0:
                ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("16x16 block maps (each cell = one codec block = one SigLIP patch)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out_dir / "block_maps.png", dpi=110)
    print("wrote", args.out_dir / "block_maps.png", "for frames", picks)


if __name__ == "__main__":
    main()
