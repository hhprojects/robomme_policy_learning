"""Replay the Layer 1 gate (src/mme_vla_suite/shared/frame_gate.py) on saved frames, 16 frames per
call like the robot, and check it before it goes into the robot:

  1. PixelGate makes the same keep/skip decisions as the offline gate test (gate_masks.npz).
  2. The vectorised motion_field equals the offline per-vector loop (codec_signals.py).
  3. The live CodecGate (zero-latency encoder): frames skipped, key moments kept and how stale
     skipped frames get, at several thresholds, next to the offline codec gate.
  4. Time per frame for each gate.

  python scripts/gate_replay.py <frames_dir> <codec_dir> <masks.npz> <out_dir>
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src" / "mme_vla_suite" / "shared"))
import codec_signals  # noqa: E402
import frame_gate as fg  # noqa: E402
from gate_test import CLOSED, SAME, WINDOW, gate_codec, longest_gap, stand_in_error  # noqa: E402

THRESHOLDS = [2, 4, 8, 16, 32]
CALL = 16


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class RecordingCodecGate(fg.CodecGate):
    """CodecGate that also keeps each frame's change, so other thresholds can be scored offline."""

    def reset(self):
        super().reset()
        self.changes = []

    def change(self, frame):
        c = super().change(frame)
        self.changes.append(c)
        return c


def run_in_calls(gate, frames, force_keep=None):
    keep = []
    for i in range(0, len(frames), CALL):
        fk = None if force_keep is None else force_keep[i:i + CALL]
        keep.append(gate(frames[i:i + CALL], fk))
    return np.concatenate(keep)


def check_motion_field(video: Path, max_frames: int = 120) -> int:
    """Compare vectorised vs loop motion_field on an offline-encoded video. Returns frames compared."""
    c = av.open(str(video))
    s = c.streams.video[0]
    s.codec_context.options = {"flags2": "+export_mvs"}
    n = 0
    for frame in c.decode(s):
        side = frame.side_data.get("MOTION_VECTORS")
        if side is None:
            continue
        mvs = side.to_ndarray()
        h, w = frame.height, frame.width
        a = codec_signals.motion_field(mvs, h, w)
        b = fg.motion_field(mvs, h, w)
        for x, y in zip(a, b):
            if not np.array_equal(x, y):
                raise AssertionError(f"motion_field differs on frame {n}")
        n += 1
        if n >= max_frames:
            break
    c.close()
    return n


def score(keep, g, events):
    kept_idx = np.flatnonzero(keep)
    err = stand_in_error(g, keep)
    covered = sum(bool(np.any(np.abs(kept_idx - e) <= WINDOW) or err[e] <= SAME) for e in events)
    return {"skip_share": round(1 - keep.mean(), 4), "events_covered": covered,
            "p95_err": round(float(np.percentile(err, 95)), 3), "longest_gap": longest_gap(keep)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("codec_dir", type=Path)
    ap.add_argument("masks", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    masks = np.load(args.masks)

    files = sorted(args.frames_dir.glob("*.npz"))
    if args.only:
        files = [f for f in files if f.stem == args.only]

    n_mv = check_motion_field(args.codec_dir / files[0].stem / "front.mp4")
    log(f"Check 2: vectorised motion_field equals the loop on {n_mv} frames")

    rows, pixel_mismatch, times = [], 0, {"pixel": [0.0, 0], "codec": [0.0, 0]}
    for i, f in enumerate(files, 1):
        name = f.stem
        d = np.load(f)
        frames = d["images"]
        n = len(frames)
        g = fg.gray(frames)
        grip = d["states"][:, 7] < CLOSED
        events = [int(e) for e in np.flatnonzero(np.diff(grip.astype(int)) != 0) + 1]
        start = int(d["exec_start_idx"])
        if start > 0:
            events.append(start)
        base = {"attempt": name, "task": name.rsplit("_ep", 1)[0], "frames": n, "events": len(events)}

        # Check 1: pixel gate, same decisions as offline.
        pg = fg.PixelGate(8)
        keep = run_in_calls(pg, frames)
        offline = masks[f"{name}|pixel|8"]
        if not np.array_equal(keep, offline):
            pixel_mismatch += 1
        times["pixel"][0] += pg.stats["gate_ms"]
        times["pixel"][1] += n

        # Check 3: live codec gate at 8, plus the same changes scored at other thresholds.
        cg = RecordingCodecGate(8)
        keep_live8 = run_in_calls(cg, frames)
        times["codec"][0] += cg.stats["gate_ms"]
        times["codec"][1] += n
        change = np.stack(cg.changes)
        assert np.array_equal(keep_live8, gate_codec(change, 8)), "live gate and offline rule disagree"
        for thr in THRESHOLDS:
            rows.append({**base, "gate": "codec_live", "threshold": thr, **score(gate_codec(change, thr), g, events)})
            rows.append({**base, "gate": "codec_offline", "threshold": thr, **score(masks[f"{name}|codec|{thr}"], g, events)})

        # Always keeping the first frame of execution.
        if start > 0:
            fk = np.zeros(n, bool)
            fk[start] = True
            keep_f = run_in_calls(fg.CodecGate(8), frames, fk)
            rows.append({**base, "gate": "codec_live_keepstart", "threshold": 8, **score(keep_f, g, events)})
        log(f"({i}/{len(files)}) {name}: {n} frames | pixel same as offline: {np.array_equal(keep, offline)} | "
            f"live codec 8 skips {100 * (1 - keep_live8.mean()):.0f}% (offline {100 * (1 - masks[f'{name}|codec|8'].mean()):.0f}%)")

    with open(args.out_dir / "replay.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print()
    log(f"Check 1: pixel gate matches the offline decisions on {len(files) - pixel_mismatch}/{len(files)} attempts")
    print(f"{'gate':>22} {'thr':>4} {'skipped':>8} {'key moments':>12} {'p95 stale':>10}")
    for gate in ("codec_offline", "codec_live", "codec_live_keepstart"):
        for thr in THRESHOLDS:
            rs = [r for r in rows if r["gate"] == gate and r["threshold"] == thr]
            if not rs:
                continue
            ev = f"{sum(r['events_covered'] for r in rs)}/{sum(r['events'] for r in rs)}"
            print(f"{gate:>22} {thr:>4} {100 * np.mean([r['skip_share'] for r in rs]):>7.1f}% {ev:>12} "
                  f"{np.mean([r['p95_err'] for r in rs]):>10.2f}")
    print()
    for k, (ms, nf) in times.items():
        log(f"Check 4: {k} gate {ms / nf:.3f} ms per frame ({nf} frames)")


if __name__ == "__main__":
    main()
