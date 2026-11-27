"""Camera-noise test for the layer 1 gate, and what the gate does to the memory FrameSamp builds.

Simulator frames are perfectly clean; a real camera adds a little random flicker to every pixel
on every frame. This adds Gaussian noise (sigma in grey levels) to each saved attempt, recomputes
the codec signals from the noisy video, and reruns both gates (codec and pixel) on the noisy
frames. Everything the gate is judged on is measured against the CLEAN frames, so the noise
itself never counts as a real difference.

Per attempt, noise level, gate and threshold:
  skip_share       frames skipped
  events_covered   grips/releases and execution start with a kept frame within +-WINDOW,
                   or that look the same as their stand-in
  p95_err          how stale skipped frames get (largest block, grey levels, clean frames)
Memory check (offline stand-in for "does the memory get better"): every STEP frames, FrameSamp
picks BUDGET frames evenly from the frames stored so far (all frames without a gate, kept frames
with one), and we score that memory:
  mem_err          mean difference between each past frame and its closest memory frame
                   (is every past moment shown somewhere in memory? block means; lower is better)
  mem_event_dist   mean frames from each past event to the nearest memory frame (lower is better)
  mem_dup_slots    memory slots holding the same picture as the slot before (wasted; lower is better)

  python scripts/noise_test.py <frames_dir> <out_dir> [--only NAME]
"""

import argparse
import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from codec_signals import decode_signals, encode  # noqa: E402
from gate_test import CLOSED, SAME, WINDOW, blocks, gate_codec, gate_pixel, gray, longest_gap  # noqa: E402

NOISE = [0, 2, 4, 8]                  # sigma, grey levels; 2-4 = typical camera, 8 = dim light
THRESHOLDS = [0.5, 1, 2, 4, 8, 16, 32]
BUDGET = 32                           # FrameSamp frames in memory
STEP = 16                             # frames per policy step (memory is rebuilt every step)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def even_sampling_indices(step_idx: int, token_budget: int) -> list[int]:
    """Same as mme_vla_suite.shared.data_utils.even_sampling_indices (copied to avoid the JAX import)."""
    if step_idx < token_budget:
        return list(range(step_idx + 1))
    return np.linspace(0, step_idx, token_budget, dtype=np.int32).tolist()


def add_noise(frames: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma == 0:
        return frames
    rng = np.random.default_rng(seed)
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        out[i] = np.clip(np.rint(f + rng.normal(0, sigma, f.shape)), 0, 255).astype(np.uint8)
    return out


class CleanDiff:
    """Largest-block mean |difference| between two clean frames, cached."""

    def __init__(self, g: np.ndarray):
        self.g, self.cache = g, {}

    def __call__(self, i: int, j: int) -> float:
        if i == j:
            return 0.0
        k = (min(i, j), max(i, j))
        if k not in self.cache:
            self.cache[k] = float(blocks(np.abs(self.g[k[0]] - self.g[k[1]])).max())
        return self.cache[k]


def gate_metrics(keep: np.ndarray, events: list[int], D: CleanDiff) -> dict:
    kept_idx = np.flatnonzero(keep)
    err = np.zeros(len(keep), np.float32)
    rep = 0
    for t in range(len(keep)):
        if keep[t]:
            rep = t
        else:
            err[t] = D(t, rep)
    covered = sum(bool(np.any(np.abs(kept_idx - e) <= WINDOW) or err[e] <= SAME) for e in events)
    return {"skip_share": round(1 - keep.mean(), 4), "events_covered": covered,
            "mean_err": round(float(err.mean()), 3), "p95_err": round(float(np.percentile(err, 95)), 3),
            "longest_gap": longest_gap(keep)}


def memory_metrics(keep: np.ndarray, events: list[int], D: CleanDiff, bm: np.ndarray) -> dict:
    """bm: (n, 256) clean block means, for a fast 'closest memory frame' search."""
    n = len(keep)
    kept_idx = np.flatnonzero(keep)
    errs, dists, dups = [], [], []
    for t in list(range(STEP - 1, n, STEP)) or [n - 1]:
        stored = kept_idx[kept_idx <= t]
        mem = stored[even_sampling_indices(len(stored) - 1, BUDGET)]
        # Each past frame against its closest memory frame (largest block, difference of block means).
        gap = np.abs(bm[: t + 1, None, :] - bm[None, mem, :]).max(axis=2).min(axis=1)
        errs.append(gap.mean())
        ev = [e for e in events if e <= t]
        if ev:
            dists.append(np.mean([np.abs(mem - e).min() for e in ev]))
        dups.append(sum(D(a, b) <= SAME for a, b in zip(mem[:-1], mem[1:])))
    return {"mem_err": round(float(np.mean(errs)), 3),
            "mem_event_dist": round(float(np.mean(dists)), 2) if dists else None,
            "mem_dup_slots": round(float(np.mean(dups)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", help="run one attempt, e.g. PickXtimes_ep0")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(args.frames_dir.glob("*.npz"))
    if args.only:
        files = [f for f in files if f.stem == args.only]
    rows = []
    t_all = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="noise_test_"))
    for i, f in enumerate(files, 1):
        t0 = time.perf_counter()
        name, task = f.stem, f.stem.rsplit("_ep", 1)[0]
        d = np.load(f)
        clean = d["images"]
        n = len(clean)
        g_clean = gray(clean)
        D = CleanDiff(g_clean)
        bm = blocks(g_clean).reshape(n, -1)
        grip = d["states"][:, 7] < CLOSED
        events = [int(e) for e in np.flatnonzero(np.diff(grip.astype(int)) != 0) + 1]
        start = int(d["exec_start_idx"])
        if start > 0:
            events.append(start)
        base = {"attempt": name, "task": task, "frames": n, "events": len(events)}

        # No gate: FrameSamp over every frame (today's memory).
        keep_all = np.ones(n, bool)
        rows.append({**base, "noise": 0, "method": "none", "threshold": 0,
                     **gate_metrics(keep_all, events, D), **memory_metrics(keep_all, events, D, bm)})

        for sigma in NOISE:
            noisy = add_noise(clean, sigma, seed=i * 100 + sigma)
            video = tmp / f"{name}_n{sigma}.mp4"
            encode(noisy, video, crf=23, preset="veryfast", scenecut=40, fps=30)
            sig, _, _ = decode_signals(video)
            video.unlink()
            change = np.stack(sig["residual"]) + np.stack(sig["motion"])
            g_noisy = gray(noisy)
            floor = float(np.median(blocks(np.abs(np.diff(g_noisy, axis=0))).max(axis=(1, 2))))
            for method in ("codec", "pixel"):
                for thr in THRESHOLDS:
                    keep = gate_codec(change, thr) if method == "codec" else gate_pixel(g_noisy, thr)
                    rows.append({**base, "noise": sigma, "method": method, "threshold": thr,
                                 **gate_metrics(keep, events, D), **memory_metrics(keep, events, D, bm)})
            at8 = {m: next(r for r in rows[::-1] if r["attempt"] == name and r["noise"] == sigma
                           and r["method"] == m and r["threshold"] == 8) for m in ("codec", "pixel")}
            log(f"  noise {sigma}: frame-to-frame floor {floor:.1f} | at threshold 8 skipped "
                f"codec {100 * at8['codec']['skip_share']:.0f}%, pixel {100 * at8['pixel']['skip_share']:.0f}%")
        log(f"({i}/{len(files)}) {name}: {n} frames, {len(events)} events, {time.perf_counter() - t0:.0f} s")

    with open(args.out_dir / "sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    keys = sorted({(r["noise"], r["method"], r["threshold"]) for r in rows},
                  key=lambda k: (k[1] != "none", k[1], k[0], k[2]))
    for noise, method, thr in keys:
        rs = [r for r in rows if (r["noise"], r["method"], r["threshold"]) == (noise, method, thr)]
        mean = lambda c: round(float(np.mean([r[c] for r in rs if r[c] is not None])), 3)  # noqa: E731
        summary.append({
            "noise": noise, "method": method, "threshold": thr, "skip_share": mean("skip_share"),
            "events_covered": f"{sum(r['events_covered'] for r in rs)}/{sum(r['events'] for r in rs)}",
            "p95_err": mean("p95_err"), "mem_err": mean("mem_err"),
            "mem_event_dist": mean("mem_event_dist"), "mem_dup_slots": mean("mem_dup_slots"),
        })
    with open(args.out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print()
    hdr = list(summary[0])
    print(" ".join(f"{h:>14}" for h in hdr))
    for r in summary:
        print(" ".join(f"{str(r[h]):>14}" for h in hdr))
    log(f"Done in {time.perf_counter() - t_all:.0f} s. Wrote sweep.csv and summary.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
