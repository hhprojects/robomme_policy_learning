"""Stage 3.1 summary: one row per attempt, then one row per task.

  python scripts/summarize_codec_signals.py <codec_results_dir>
Reads every <dir>/<attempt>/signals.npz and summary.json; writes summary.csv and by_task.csv.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

ACTIVE = 1.0   # block residual above this = block changed
CLOSED = 0.03  # gripper width below this = holding


def attempt_row(d: Path) -> dict:
    s = np.load(d / "signals.npz")
    info = json.loads((d / "summary.json").read_text())
    r, m, p, g = s["residual"], s["motion"], s["pixdiff"], s["gripper"]
    act = r > ACTIVE
    per_frame = act.sum(axis=(1, 2))
    mm = m.mean(axis=(1, 2))
    ev = np.flatnonzero(np.diff((g < CLOSED).astype(int)) != 0) + 1
    task, ep = d.name.rsplit("_ep", 1)
    pm = p.mean(axis=(1, 2))
    return {
        "attempt": d.name,
        "task": task,
        "frames": len(r),
        "i_frames": len(info["i_frames"]),
        "active_blocks_median": float(np.median(per_frame)),
        "active_blocks_max": int(per_frame.max()),
        "blocks_ever_active": int(act.any(axis=0).sum()),
        "static_frame_share": round(float((per_frame == 0).mean()), 3),
        "grip_events": len(ev),
        # Below 1: grip/release happens when motion is lower than usual.
        "motion_at_grip_vs_mean": round(float(mm[ev].mean() / mm.mean()), 2) if len(ev) and mm.mean() > 0 else None,
        "corr_motion_pixdiff": round(float(np.corrcoef(mm, pm)[0, 1]), 2) if pm.std() > 0 else None,
        "encode_ms_per_frame": info["ms_per_frame"]["encode"],
        "video_mb": info["video_mb"],
        "raw_mb": info["raw_mb"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=Path)
    args = ap.parse_args()

    rows = [attempt_row(d) for d in sorted(args.results_dir.iterdir()) if (d / "signals.npz").exists()]
    with open(args.results_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    cols = ["active_blocks_median", "blocks_ever_active", "static_frame_share",
            "motion_at_grip_vs_mean", "corr_motion_pixdiff", "encode_ms_per_frame"]
    task_rows = []
    for task, rs in sorted(by_task.items()):
        row = {"task": task, "attempts": len(rs), "i_frames_after_0": sum(r["i_frames"] - 1 for r in rs),
               "grip_events": sum(r["grip_events"] for r in rs)}
        for c in cols:
            vals = [r[c] for r in rs if r[c] is not None]
            row[c] = round(float(np.mean(vals)), 3) if vals else None
        task_rows.append(row)
    with open(args.results_dir / "by_task.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0]))
        w.writeheader()
        w.writerows(task_rows)

    head = ["task", "attempts", "i_frames_after_0", "active_blocks_median", "blocks_ever_active",
            "static_frame_share", "grip_events", "motion_at_grip_vs_mean", "corr_motion_pixdiff"]
    short = ["task", "n", "extraI", "activeBlk", "everBlk", "static", "grips", "gripMot", "corrPix"]
    print(" ".join(f"{h:>18}" if i == 0 else f"{h:>9}" for i, h in enumerate(short)))
    for r in task_rows:
        print(" ".join(f"{str(r[h]):>18}" if i == 0 else f"{str(r[h]):>9}" for i, h in enumerate(head)))
    print(f"\n{len(rows)} attempts. Wrote summary.csv and by_task.csv to {args.results_dir}")


if __name__ == "__main__":
    main()
