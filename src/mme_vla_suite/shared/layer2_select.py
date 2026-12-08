"""Layer 2 · Selection: pick FrameSamp's memory frames by importance instead of by time alone.

Every frame so far gets an importance score; two versions turn the scores into memory frames.

Score (one formula for both versions)
    score_i = FLOOR + change_i + GRIP * grip_i

    change_i  how much the scene changed at frame i, as a RANK from 0 to 1: the share of the
              history so far that changed less. Two codec signals are ranked separately and
              averaged: the residual (grey levels left after motion compensation) and the motion
              length (pixels). Ranking removes their units, so neither can swamp the other, and
              works the same on every task.
    grip_i    1 on a frame where the gripper closes or opens (grip_events), else 0.
    GRIP      "one memory slot's worth" of score: (sum of FLOOR + change over the history) / (n - 1).
              So in version B each grip or release earns about one memory frame, and in version A
              a grip always beats any change inside its window.
    FLOOR     a small constant for every frame, so quiet stretches still get some memory.
              Bigger FLOOR = closer to even spacing.

Version A (window, "l2a"): start from even spacing; each memory frame takes the highest-scoring
    frame within +-WINDOW frames of its even position (ties: the one closest to even).
Version B (spread, "l2b"): lay the frames along a ruler where each frame's length is its score,
    then place the memory frames evenly along that ruler: busy stretches get many frames,
    quiet stretches few.

Both versions, like even spacing:
    - keep frame 0 and the newest frame, and exactly n frames (all frames while there are <= n);
    - keep frames in time order with no repeats: a frame can't be picked before the frame the
      previous slot picked, and leaves room for the slots still to fill (overlap prevention);
    - become exactly even spacing when every frame scores the same.
"""
import numpy as np

from mme_vla_suite.shared.memory_select import even_indices, grip_events

FLOOR = 0.5     # default floor (set from the offline check on saved attempts)
WINDOW = 4      # version A: the tolerance test found +-4 frames free


def rank01(x: np.ndarray) -> np.ndarray:
    """Share of the other values that are smaller, 0..1; ties share the average rank."""
    if len(x) < 2:
        return np.zeros(len(x))
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    below = np.cumsum(cnt) - cnt
    return ((below + (cnt - 1) / 2) / (len(x) - 1))[inv]


def scores(residual: np.ndarray, motion: np.ndarray, gripper: np.ndarray, n: int,
           floor: float = FLOOR) -> tuple[np.ndarray, list[int]]:
    """Importance of every frame 0..now. Returns (scores, grip/release frames)."""
    change = (rank01(residual) + rank01(motion)) / 2
    base = floor + change
    events = grip_events(gripper)
    g = np.zeros(len(base))
    g[events] = 1.0
    grip_worth = base.sum() / max(n - 1, 1)
    return base + grip_worth * g, events


def _fix_order(out: list[int], step: int) -> list[int]:
    """Make picks strictly increasing with frame 0 and the newest frame fixed."""
    m = len(out)
    out[0], out[-1] = 0, step
    for i in range(1, m - 1):                       # no repeats, no going backwards
        out[i] = max(out[i], out[i - 1] + 1)
    for i in range(m - 2, 0, -1):                   # leave room for the later slots
        out[i] = min(out[i], out[i + 1] - 1)
    return out


def window_indices(step: int, n: int, score: np.ndarray, window: int = WINDOW) -> list[int]:
    """Version A: each even slot takes the best-scoring frame within +-window of itself."""
    idx = even_indices(step, n)
    if step < n:
        return idx
    m = len(idx)
    out = [0]
    for i in range(1, m - 1):
        lo = max(idx[i] - window, out[-1] + 1)         # after the previous slot's pick (no overlap)
        hi = min(idx[i] + window, step - (m - 1 - i))  # room for the slots still to fill
        cand = np.arange(lo, hi + 1)
        s = score[cand]
        best = cand[s == s.max()]
        out.append(int(best[np.argmin(np.abs(best - idx[i]))]))   # ties: closest to even
    out.append(step)
    return out


def spread_indices(step: int, n: int, score: np.ndarray) -> list[int]:
    """Version B: memory frames placed evenly along the cumulative score."""
    if step < n:
        return even_indices(step, n)
    # Frame i covers the ruler from start[i] to end[i] (its length is its score). Targets are
    # n evenly spaced points from frame 0's start to the newest frame's start; each picks the
    # frame whose stretch it falls in. With equal scores this is exactly np.linspace(..., int32).
    end = np.cumsum(score)
    start = end - score
    targets = np.linspace(start[0], start[-1], n)
    picks = np.searchsorted(end, targets, side="right").clip(0, step)
    return _fix_order([int(p) for p in picks], step)


def select(rule: str, step: int, n: int, residual, motion, gripper,
           floor: float = FLOOR, window: int = WINDOW) -> tuple[list[int], dict]:
    """Memory frames for 'l2a' or 'l2b', plus what the rule did (for the run logs)."""
    sc, events = scores(np.asarray(residual, float), np.asarray(motion, float),
                        np.asarray(gripper, float), n, floor)
    idx = window_indices(step, n, sc, window) if rule == "l2a" else spread_indices(step, n, sc)
    even = even_indices(step, n)
    moves = [abs(a - b) for a, b in zip(idx, even)]
    inner = [e for e in events if 0 < e < step]
    info = {"moved": int(sum(m > 0 for m in moves)), "max_move": int(max(moves, default=0)),
            "grips": len(inner), "grips_in_memory": int(len(set(inner) & set(idx)))}
    return idx, info
