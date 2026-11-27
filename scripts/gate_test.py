"""Offline test of the layer 1 gate on saved attempts.

The gate keeps a new frame only if it differs enough from the LAST KEPT frame; otherwise the
frame is skipped (no SigLIP, nothing stored). Two ways to measure "differs":
  codec: change since the last kept frame, from the codec's per-block residual + motion
         (from codec_signals.py), added up frame by frame and reset whenever a frame is kept.
  pixel: plain pixel difference between the frame and the last kept frame, per block.
Each is tried at several thresholds. For each attempt and threshold we record:
  skip_share       frames skipped (saving in SigLIP time and storage)
  events_covered   grips/releases and the start of execution with a kept frame within +-WINDOW frames,
                   or whose frame looks the same as the kept frame standing in for it
  mean_err, p95_err how different a frame is from the kept frame standing in for it
                   (largest block, mean |pixel difference|, 0-255 grey levels)
  longest_gap      longest run of frames with no kept frame

  python scripts/gate_test.py <frames_dir> <codec_dir> <out_dir>
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

BLOCK = 16
CLOSED = 0.03      # gripper width below this = holding
WINDOW = 8         # frames either side of an event
SAME = 0.5         # largest-block difference (grey levels) treated as the same picture
THRESHOLDS = {
    "codec": [0.5, 1, 2, 4, 8, 16, 32],
    "pixel": [0.5, 1, 2, 4, 8, 16, 32],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def blocks(x: np.ndarray) -> np.ndarray:
    """(..., H, W) -> (..., H/16, W/16) block means."""
    *lead, h, w = x.shape
    return x.reshape(*lead, h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(-3, -1))


def gray(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def gate_codec(change: np.ndarray, thr: float) -> np.ndarray:
    keep = np.zeros(len(change), bool)
    keep[0] = True
    acc = np.zeros(change.shape[1:], np.float32)
    for t in range(1, len(change)):
        acc += change[t]
        if acc.max() > thr:
            keep[t] = True
            acc[:] = 0
    return keep


def gate_pixel(g: np.ndarray, thr: float) -> np.ndarray:
    keep = np.zeros(len(g), bool)
    keep[0] = True
    last = g[0]
    for t in range(1, len(g)):
        if blocks(np.abs(g[t] - last)).max() > thr:
            keep[t] = True
            last = g[t]
    return keep


def stand_in_error(g: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """For each frame, largest-block difference from the kept frame standing in for it."""
    err = np.zeros(len(g), np.float32)
    rep = 0
    for t in range(len(g)):
        if keep[t]:
            rep = t
        else:
            err[t] = blocks(np.abs(g[t] - g[rep])).max()
    return err


def longest_gap(keep: np.ndarray) -> int:
    idx = np.flatnonzero(keep)
    return int(np.diff(np.append(idx, len(keep))).max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("codec_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(args.frames_dir.glob("*.npz"))
    rows = []
    t_all = time.perf_counter()
    for i, f in enumerate(files, 1):
        name = f.stem
        d = np.load(f)
        s = np.load(args.codec_dir / name / "signals.npz")
        g = gray(d["images"])
        n = len(g)
        start = int(d["exec_start_idx"])
        grip = d["states"][:, 7] < CLOSED
        events = list(np.flatnonzero(np.diff(grip.astype(int)) != 0) + 1)
        if start > 0:
            events.append(start)
        change = s["residual"] + s["motion"]  # per frame, per block, vs the previous frame

        for method, thrs in THRESHOLDS.items():
            for thr in thrs:
                keep = gate_codec(change, thr) if method == "codec" else gate_pixel(g, thr)
                kept_idx = np.flatnonzero(keep)
                err = stand_in_error(g, keep)
                # Covered: a kept frame near the event, or the event frame looks the same as its stand-in.
                covered = sum(bool(np.any(np.abs(kept_idx - e) <= WINDOW) or err[e] <= SAME) for e in events)
                rows.append({
                    "attempt": name, "task": name.rsplit("_ep", 1)[0], "method": method, "threshold": thr,
                    "frames": n, "kept": int(keep.sum()), "skip_share": round(1 - keep.mean(), 4),
                    "events": len(events), "events_covered": covered,
                    "mean_err": round(float(err.mean()), 3), "p95_err": round(float(np.percentile(err, 95)), 3),
                    "longest_gap": longest_gap(keep),
                })
        log(f"({i}/{len(files)}) {name}: {n} frames, {len(events)} events")

    with open(args.out_dir / "sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summary across all attempts, per method and threshold.
    summary = []
    for method, thrs in THRESHOLDS.items():
        for thr in thrs:
            rs = [r for r in rows if r["method"] == method and r["threshold"] == thr]
            ev = sum(r["events"] for r in rs)
            summary.append({
                "method": method, "threshold": thr,
                "skip_share": round(float(np.mean([r["skip_share"] for r in rs])), 3),
                "skip_min_task": round(min(np.mean([r["skip_share"] for r in rs if r["task"] == t])
                                           for t in {r["task"] for r in rs}), 3),
                "skip_max_task": round(max(np.mean([r["skip_share"] for r in rs if r["task"] == t])
                                           for t in {r["task"] for r in rs}), 3),
                "events_covered": f"{sum(r['events_covered'] for r in rs)}/{ev}",
                "mean_err": round(float(np.mean([r["mean_err"] for r in rs])), 2),
                "p95_err": round(float(np.mean([r["p95_err"] for r in rs])), 2),
                "longest_gap_max": max(r["longest_gap"] for r in rs),
            })
    with open(args.out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print()
    hdr = ["method", "threshold", "skip_share", "skip_min_task", "skip_max_task", "events_covered",
           "mean_err", "p95_err", "longest_gap_max"]
    print(" ".join(f"{h:>15}" for h in hdr))
    for r in summary:
        print(" ".join(f"{str(r[h]):>15}" for h in hdr))
    log(f"Done in {time.perf_counter() - t_all:.0f} s. Wrote sweep.csv and summary.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
