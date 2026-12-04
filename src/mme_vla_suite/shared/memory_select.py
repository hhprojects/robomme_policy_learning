"""Layer 2 robot tests: other ways to pick FrameSamp's memory frames (numpy only, no JAX).

FrameSamp keeps `n` frames evenly spaced from frame 0 to now. Two test rules change that:

  nudge   move each memory frame randomly by up to +-k frames (frame 0 and the newest frame stay).
          Tolerance test: how far from even spacing can memory move before success drops?
  grips   snap the nearest even frame onto every grip (first closed frame) and every release
          (first open frame after a grip), so memory always shows each one. The rest stay even.
          Direct test: does keeping frames on grips raise success?

Both keep exactly the same number of frames as even spacing, in time order, with no repeats.
Grips use the same rule as the premise check (results/layer2_premise/premise.py).
"""
import numpy as np

CLOSED = 0.03   # gripper width (state[7]) below this = holding
MIN_RUN = 3     # ignore open/closed flickers shorter than this
GRIPPER = 7     # index of the gripper width in the robot state


def even_indices(step_idx: int, n: int) -> list[int]:
    """Same as data_utils.even_sampling_indices."""
    if step_idx < n:
        return list(range(step_idx + 1))
    return np.linspace(0, step_idx, n, dtype=np.int32).tolist()


def nudge_indices(step_idx: int, n: int, k: int, rng: np.random.Generator) -> list[int]:
    """Even spacing, then each middle frame moves by a random whole number in [-k, k].
    A frame can't pass its neighbours, so order and count stay the same."""
    idx = even_indices(step_idx, n)
    if k <= 0 or len(idx) < 3 or step_idx < n:
        return idx
    out = [idx[0]]
    m = len(idx)
    for i in range(1, m - 1):
        lo = out[-1] + 1                    # after the previous frame
        hi = step_idx - (m - 1 - i)         # leave room for the frames still to place
        out.append(int(np.clip(idx[i] + rng.integers(-k, k + 1), lo, hi)))
    out.append(idx[-1])
    return out


def _runs(b: np.ndarray):
    """(start, end) of each run of True, inclusive."""
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def grip_events(gripper: np.ndarray) -> list[int]:
    """Frames where a grip starts and where the release after it starts, flickers removed.
    `gripper` is the gripper width for frames 0..now. A grip still under MIN_RUN frames
    at the newest frame is not counted yet (it may be a flicker)."""
    c = gripper < CLOSED
    for s, e in _runs(~c):                  # fill short open gaps inside a grip
        if 0 < s and e < len(c) - 1 and e - s + 1 < MIN_RUN:
            c[s:e + 1] = True
    events = []
    for s, e in _runs(c):
        if e - s + 1 < MIN_RUN:
            continue
        events.append(int(s))               # grip
        if e + 1 < len(c):
            events.append(int(e + 1))       # release
    return events


def grip_indices(step_idx: int, n: int, gripper: np.ndarray) -> tuple[list[int], int]:
    """Even spacing, with the nearest free even frame moved onto each grip and release.
    Frame 0 and the newest frame always stay. If there are more events than free slots,
    the newest events win. Returns (indices, number of events placed)."""
    idx = even_indices(step_idx, n)
    if step_idx < n:
        return idx, 0                       # every frame is already in memory
    events = [e for e in grip_events(gripper[:step_idx + 1]) if 0 < e < step_idx]
    slots = idx[1:-1]                       # even frames that may move
    free = list(range(len(slots)))          # slots not yet used for an event
    placed = set()
    for e in reversed(events):              # newest first, so they win if slots run out
        if not free:
            break
        if e in placed:
            continue
        j = min(free, key=lambda f: abs(slots[f] - e))
        slots[j] = e
        free.remove(j)
        placed.add(e)
    # Fixed frames that collide with a moved one: shift them to the nearest unused frame.
    used = {idx[0], idx[-1]} | placed
    for f in free:
        if slots[f] in used:
            c = slots[f]
            for d in range(1, step_idx):
                for cand in (c - d, c + d):
                    if 0 < cand < step_idx and cand not in used:
                        slots[f] = cand
                        break
                else:
                    continue
                break
        used.add(slots[f])
    return sorted([idx[0], *slots, idx[-1]]), len(placed)
