"""Layer 1 · Gate: skip memory frames that look the same as the last kept frame, before SigLIP.

Each new memory frame is compared with the LAST KEPT frame on a 16x16 grid of 16-pixel blocks
(the same grid as SigLIP's patches on a 256x256 frame). A frame is kept when some block has
changed by more than the threshold; otherwise it is skipped and never encoded or stored.

  PixelGate  largest block's mean |grey difference| from the last kept frame.
  CodecGate  runs a live H.264 encoder + decoder over the frames and adds up each block's
             codec change (residual after motion + motion length) since the last kept frame.
  CodecNormGate  the same, with residual and motion each divided by its typical size first.

Both keep the first frame of an episode, and any frame passed in `force_keep`. Call reset()
when a new episode starts. Only numpy and PyAV are needed (no model), so the gate can be
replayed on saved frames: see scripts/gate_replay.py.
"""

from __future__ import annotations

import time
from fractions import Fraction

import numpy as np

BLOCK = 16
_GRAY = np.array([0.299, 0.587, 0.114], np.float32)


def gray(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ _GRAY


def block_mean(x: np.ndarray) -> np.ndarray:
    """(H, W) -> (H/16, W/16) mean of each 16x16 block."""
    h, w = x.shape
    return x.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


class _Gate:
    name = "none"

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self.stats = {"frames": 0, "kept": 0, "gate_ms": 0.0}
        self.reset()

    def reset(self) -> None:
        self.stats = {"frames": 0, "kept": 0, "gate_ms": 0.0}

    def __call__(self, frames: np.ndarray, force_keep: np.ndarray | None = None) -> np.ndarray:
        """frames: (t, h, w, 3) uint8 from one camera. Returns a (t,) bool keep mask."""
        t0 = time.perf_counter()
        keep = np.zeros(len(frames), bool)
        for i, f in enumerate(frames):
            keep[i] = self._step(f, bool(force_keep[i]) if force_keep is not None else False)
        self.stats["frames"] += len(frames)
        self.stats["kept"] += int(keep.sum())
        self.stats["gate_ms"] += (time.perf_counter() - t0) * 1000
        return keep

    def _step(self, frame: np.ndarray, force: bool) -> bool:
        raise NotImplementedError


class PixelGate(_Gate):
    name = "pixel"

    def reset(self) -> None:
        super().reset()
        self._last = None

    def _step(self, frame: np.ndarray, force: bool) -> bool:
        g = gray(frame)
        if self._last is None or force or block_mean(np.abs(g - self._last)).max() > self.threshold:
            self._last = g
            return True
        return False


class CodecGate(_Gate):
    """Live H.264 codec gate. Encoder settings match the offline tests, plus zero latency
    (no look-ahead), so each frame's motion vectors are available as soon as it is encoded."""

    name = "codec"

    def __init__(self, threshold: float, crf: int = 23, preset: str = "veryfast", fps: int = 30):
        self.crf, self.preset, self.fps = crf, preset, fps
        self._enc = self._dec = None
        super().__init__(threshold)

    def reset(self) -> None:
        super().reset()
        self._enc = self._dec = None
        self._prev = None      # previous decoded grey frame
        self._acc = None       # change added up since the last kept frame
        self._pts = 0
        self._first = True

    def _open(self, h: int, w: int) -> None:
        import av

        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height, enc.pix_fmt = w, h, "yuv420p"
        enc.time_base = Fraction(1, self.fps)
        enc.framerate = Fraction(self.fps, 1)
        # One thread: frames are tiny, and x264's default picks threads from the CPU count (128 on an
        # NSCC node), which made encoding ~15x slower and the output depend on the machine.
        enc.thread_count = 1
        enc.options = {
            "crf": str(self.crf),
            "preset": self.preset,
            "tune": "zerolatency",
            "threads": "1",
            "x264-params": "bframes=0:ref=1:keyint=100000:min-keyint=1:scenecut=40",
        }
        enc.open()
        dec = av.CodecContext.create("h264", "r")
        dec.thread_count = 1
        dec.options = {"flags2": "+export_mvs"}
        dec.open()
        self._enc, self._dec = enc, dec

    def change(self, frame: np.ndarray) -> np.ndarray:
        """Encode + decode one frame; return its (16, 16) per-block residual + motion vs the previous frame."""
        import av

        h, w = frame.shape[:2]
        if self._enc is None:
            self._open(h, w)
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
        vf.pts = self._pts
        self._pts += 1
        decoded = []
        for pkt in self._enc.encode(vf):
            decoded.extend(self._dec.decode(pkt))
        if len(decoded) != 1:
            raise RuntimeError(f"codec gate expected 1 decoded frame per input, got {len(decoded)}")
        return self._signals(decoded[0])

    def _signals(self, frame) -> np.ndarray:
        cur = frame.to_ndarray(format="gray").astype(np.float32)
        h, w = cur.shape
        motion = np.zeros((h // BLOCK, w // BLOCK), np.float32)
        if self._prev is None or int(frame.pict_type) == 1:   # first or I-frame: no prediction
            residual = block_mean(np.abs(cur - self._prev)) if self._prev is not None else np.zeros_like(motion)
        else:
            side = frame.side_data.get("MOTION_VECTORS")
            mvs = side.to_ndarray() if side is not None else None
            dx4, dy4, cov4 = motion_grid(mvs, h, w)
            pred = predict_moving(self._prev, dx4, dy4, cov4)
            c = BLOCK // _G   # 4-pixel cells per block side
            motion = np.hypot(dx4, dy4).reshape(h // BLOCK, c, w // BLOCK, c).mean(axis=(1, 3))
            residual = block_mean(np.abs(cur - pred))
        self._prev = cur
        # The two parts in their own units (grey levels, pixels), for Layer 2's ranked score.
        self.last_blocks = (residual, motion)
        self.last_parts = (float(residual.max()), float(motion.max()))
        return (residual + motion).astype(np.float32)   # Layer 1 adds them as they are

    def _step(self, frame: np.ndarray, force: bool) -> bool:
        c = self.change(frame)
        if self._first:
            self._first = False
            self._acc = np.zeros_like(c)
            return True
        self._acc += c
        if force or self._acc.max() > self.threshold:
            self._acc[:] = 0
            return True
        return False

    def close(self) -> None:
        self._enc = self._dec = None


_G = 4   # H.264 partitions are multiples of 4 pixels


def motion_field(mvs, h: int, w: int):
    """Per-pixel motion (dx, dy) and which pixels had a vector, from the decoder's motion vectors.
    (dx, dy) points from the current pixel to where it was predicted from."""
    expand = lambda a: np.repeat(np.repeat(a, _G, axis=0), _G, axis=1)  # noqa: E731
    return tuple(expand(a) for a in motion_grid(mvs, h, w))


def predict_moving(prev: np.ndarray, dx4: np.ndarray, dy4: np.ndarray, cov4: np.ndarray) -> np.ndarray:
    """Same result as np.where(covered, predict(prev, dx, dy), prev), but only computes the 4-pixel
    cells that actually moved: everywhere else the prediction is the previous frame itself."""
    pred = prev.copy()
    cy, cx = np.nonzero(cov4 & ((dx4 != 0) | (dy4 != 0)))
    if len(cy) == 0:
        return pred
    h, w = prev.shape
    off = np.arange(_G)
    yy = (cy[:, None, None] * _G + off[None, :, None]).repeat(_G, axis=2)   # (k, 4, 4)
    xx = (cx[:, None, None] * _G + off[None, None, :]).repeat(_G, axis=1)
    sy = np.clip(np.rint(yy + dy4[cy, cx][:, None, None]).astype(np.int64), 0, h - 1)
    sx = np.clip(np.rint(xx + dx4[cy, cx][:, None, None]).astype(np.int64), 0, w - 1)
    pred[yy, xx] = prev[sy, sx]
    return pred


def motion_grid(mvs, h: int, w: int):
    """Motion (dx, dy) and coverage on the 4-pixel grid, painted from the decoder's motion vectors."""
    g = _G
    gh, gw = h // g, w // g
    dx4 = np.zeros((gh, gw), np.float32)
    dy4 = np.zeros((gh, gw), np.float32)
    cov4 = np.zeros((gh, gw), bool)
    if mvs is not None and len(mvs):
        bw = mvs["w"].astype(np.int64)
        bh = mvs["h"].astype(np.int64)
        x0 = np.clip(mvs["dst_x"].astype(np.int64) - bw // 2, 0, w)
        y0 = np.clip(mvs["dst_y"].astype(np.int64) - bh // 2, 0, h)
        x1 = np.clip(x0 + bw, 0, w)
        y1 = np.clip(y0 + bh, 0, h)
        scale = mvs["motion_scale"].astype(np.float32)
        scale[scale == 0] = 1.0
        mx = mvs["motion_x"].astype(np.float32) / scale
        my = mvs["motion_y"].astype(np.float32) / scale
        cx0, cy0 = x0 // g, y0 // g
        nx, ny = np.maximum((x1 - x0) // g, 0), np.maximum((y1 - y0) // g, 0)
        n = nx * ny
        keep = n > 0
        idx = np.repeat(np.arange(len(n))[keep], n[keep])
        start = np.repeat(np.cumsum(n[keep]) - n[keep], n[keep])
        k = np.arange(len(idx)) - start
        cy = cy0[idx] + k // nx[idx]
        cx = cx0[idx] + k % nx[idx]
        dx4[cy, cx] = mx[idx]
        dy4[cy, cx] = my[idx]
        cov4[cy, cx] = True
    return dx4, dy4, cov4


def predict(prev: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Motion-compensated prediction of the current frame from the previous decoded frame."""
    h, w = prev.shape
    yy, xx = np.mgrid[0:h, 0:w]
    sy = np.clip(np.rint(yy + dy).astype(np.int64), 0, h - 1)
    sx = np.clip(np.rint(xx + dx).astype(np.int64), 0, w - 1)
    return prev[sy, sx]


class CodecNormGate(CodecGate):
    """Codec gate with the two signals on one scale. Today's CodecGate adds residual (grey levels)
    and motion (pixels) as they are, so residual makes up ~73% of the sum. Here each is divided by
    its typical size first: the median largest block per frame on the 48 saved baseline attempts.
    Threshold 1.26 keeps the same share of frames as CodecGate at 8 (67.7% on those attempts)."""

    name = "codecn"
    RESIDUAL_SCALE = 7.59   # grey levels
    MOTION_SCALE = 3.82     # pixels

    def change(self, frame: np.ndarray) -> np.ndarray:
        super().change(frame)
        residual, motion = self.last_blocks
        return (residual / self.RESIDUAL_SCALE + motion / self.MOTION_SCALE).astype(np.float32)


class ChangeMeter:
    """Layer 2: how much each frame changed vs the previous one, as two codec signals.
    Runs its own H.264 encoder + decoder (the same settings as the codec gate), on every frame,
    whether or not a gate is on. Returns (residual, motion): the largest 16x16 block's residual
    after motion compensation (grey levels) and its mean motion length (pixels)."""

    def __init__(self):
        self._codec = CodecGate(threshold=0.0)

    def reset(self) -> None:
        self._codec.reset()

    def __call__(self, frames: np.ndarray) -> list[tuple[float, float]]:
        out = []
        for f in frames:
            self._codec.change(f)
            out.append(self._codec.last_parts)
        return out


def make_gate(kind: str | None, threshold: float = 8.0):
    """'none' / None -> no gate; 'pixel' or 'codec' -> that gate."""
    if kind in (None, "", "none"):
        return None
    if kind == "pixel":
        return PixelGate(threshold)
    if kind == "codec":
        return CodecGate(threshold)
    if kind == "codecn":
        return CodecNormGate(threshold)
    raise ValueError(f"unknown gate {kind!r}; use none, pixel, codec or codecn")
