"""Stage 3.1: get codec signals from one attempt's saved front-camera frames.

Encodes the frames as H.264 (low delay: no B-frames, one reference frame), decodes them
with motion-vector export on, and records per frame:
  frame type (I/P), compressed size, motion vectors, residual and intra blocks,
all on the 16x16 block grid (16-pixel blocks on 256x256 frames). Also records a plain
pixel difference on the same grid, as the simple alternative.

Runs on a laptop CPU with PyAV (no simulator, model or GPU):
  python scripts/codec_signals.py <frames.npz> <out_dir>
"""

import argparse
import json
import time
from pathlib import Path

import av
import numpy as np

BLOCK = 16


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_blocks(x: np.ndarray) -> np.ndarray:
    """Mean over each 16x16 block: (H, W) -> (H/16, W/16)."""
    h, w = x.shape
    return x.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def gray(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def encode(frames: np.ndarray, path: Path, crf: int, preset: str, scenecut: int, fps: int) -> float:
    """Write frames to an H.264 file. Returns seconds spent encoding."""
    h, w = frames.shape[1:3]
    out = av.open(str(path), "w")
    stream = out.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.options = {
        "crf": str(crf),
        "preset": preset,
        # Low delay: each frame only looks back one frame. Only frame 0 is a forced I-frame;
        # any later I-frame is the encoder's own scene-change decision.
        "x264-params": f"bframes=0:ref=1:keyint=100000:min-keyint=1:scenecut={scenecut}",
    }
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        for pkt in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            out.mux(pkt)
        if (i + 1) % 100 == 0:
            log(f"  encoded {i + 1}/{len(frames)} frames")
    for pkt in stream.encode():
        out.mux(pkt)
    secs = time.perf_counter() - t0
    out.close()
    return secs


def motion_field(mvs: np.ndarray, h: int, w: int):
    """Per-pixel motion (dx, dy) from the decoder's motion vectors, plus which pixels had one.

    (dx, dy) points from the current pixel to where it was predicted from in the previous frame.
    Pixels with no vector were coded as intra blocks (the codec found no good match).
    """
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    covered = np.zeros((h, w), bool)
    for m in mvs:
        x0, y0 = int(m["dst_x"]) - int(m["w"]) // 2, int(m["dst_y"]) - int(m["h"]) // 2
        x1, y1 = min(x0 + int(m["w"]), w), min(y0 + int(m["h"]), h)
        x0, y0 = max(x0, 0), max(y0, 0)
        scale = float(m["motion_scale"]) or 1.0
        dx[y0:y1, x0:x1] = m["motion_x"] / scale
        dy[y0:y1, x0:x1] = m["motion_y"] / scale
        covered[y0:y1, x0:x1] = True
    return dx, dy, covered


def predict(prev: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Motion-compensated prediction of the current frame from the previous decoded frame."""
    h, w = prev.shape
    yy, xx = np.mgrid[0:h, 0:w]
    sy = np.clip(np.rint(yy + dy).astype(int), 0, h - 1)
    sx = np.clip(np.rint(xx + dx).astype(int), 0, w - 1)
    return prev[sy, sx]


def decode_signals(path: Path):
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}

    sizes = []

    def frames():
        for packet in container.demux(stream):
            if packet.size:
                sizes.append(packet.size)
            yield from packet.decode()

    out = {k: [] for k in ("frame_type", "motion", "residual", "intra")}
    prev = None
    t0 = time.perf_counter()
    for i, frame in enumerate(frames()):
        cur = frame.to_ndarray(format="gray").astype(np.float32)
        h, w = cur.shape
        is_i = int(frame.pict_type) == 1  # 1 = I, 2 = P
        mv_side = frame.side_data.get("MOTION_VECTORS")
        mvs = mv_side.to_ndarray() if mv_side is not None else np.zeros(0)

        if prev is None or is_i:
            # No prediction from the past: the whole frame is new information.
            motion = np.zeros((h // BLOCK, w // BLOCK), np.float32)
            intra = np.ones_like(motion)
            residual = to_blocks(np.abs(cur - prev)) if prev is not None else np.zeros_like(motion)
        else:
            dx, dy, covered = motion_field(mvs, h, w)
            motion = to_blocks(np.hypot(dx, dy))
            intra = 1.0 - to_blocks(covered.astype(np.float32))
            # Residual: what motion could not explain. Intra pixels fall back to the plain change.
            pred = np.where(covered, predict(prev, dx, dy), prev)
            residual = to_blocks(np.abs(cur - pred))

        out["frame_type"].append("I" if is_i else "P")
        out["motion"].append(motion)
        out["residual"].append(residual)
        out["intra"].append(intra)
        prev = cur
        if (i + 1) % 100 == 0:
            log(f"  decoded {i + 1} frames")
    secs = time.perf_counter() - t0
    container.close()
    return out, np.array(sizes[: len(out["frame_type"])]), secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_file", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--scenecut", type=int, default=40)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Loading {args.frames_file}")
    data = np.load(args.frames_file)
    frames, states = data["images"], data["states"]
    n, h, w = frames.shape[:3]
    log(f"  {n} front-camera frames, {h}x{w}, grid {h // BLOCK}x{w // BLOCK} blocks")

    video = args.out_dir / "front.mp4"
    log(f"Step 1/3: encoding H.264 ({args.preset}, crf {args.crf}, scenecut {args.scenecut})")
    enc_s = encode(frames, video, args.crf, args.preset, args.scenecut, args.fps)
    log(f"  done in {enc_s:.2f} s ({1000 * enc_s / n:.2f} ms/frame), file {video.stat().st_size / 1e6:.2f} MB")

    log("Step 2/3: decoding with motion vectors and computing residuals")
    sig, sizes, dec_s = decode_signals(video)
    log(f"  done in {dec_s:.2f} s ({1000 * dec_s / n:.2f} ms/frame)")

    log("Step 3/3: plain pixel difference (the simple alternative)")
    t0 = time.perf_counter()
    g = gray(frames)
    pixdiff = np.zeros((n, h // BLOCK, w // BLOCK), np.float32)
    for i in range(1, n):
        pixdiff[i] = to_blocks(np.abs(g[i] - g[i - 1]))
    pix_s = time.perf_counter() - t0
    log(f"  done in {pix_s:.2f} s ({1000 * pix_s / n:.2f} ms/frame)")

    ftype = np.array(sig["frame_type"])
    np.savez_compressed(
        args.out_dir / "signals.npz",
        frame_type=ftype,
        frame_bytes=sizes,
        motion=np.stack(sig["motion"]),      # (n, 16, 16) mean motion, pixels
        residual=np.stack(sig["residual"]),  # (n, 16, 16) mean |error| after motion, 0-255
        intra=np.stack(sig["intra"]),        # (n, 16, 16) share of block coded intra
        pixdiff=pixdiff,                     # (n, 16, 16) mean |frame - previous|, 0-255
        gripper=states[:, 7],
    )
    i_frames = [int(i) for i in np.flatnonzero(ftype == "I")]
    summary = {
        "frames_file": str(args.frames_file),
        "frames": int(n),
        "grid": [h // BLOCK, w // BLOCK],
        "settings": {"codec": "libx264", "preset": args.preset, "crf": args.crf,
                     "scenecut": args.scenecut, "bframes": 0, "ref": 1},
        "i_frames": i_frames,
        "video_mb": round(video.stat().st_size / 1e6, 3),
        "raw_mb": round(frames.nbytes / 1e6, 1),
        "ms_per_frame": {"encode": round(1000 * enc_s / n, 3), "decode_and_signals": round(1000 * dec_s / n, 3),
                         "pixel_difference": round(1000 * pix_s / n, 3)},
        "frame_bytes": {"median": int(np.median(sizes)), "max": int(sizes.max())},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"I-frames at {i_frames}")
    log(f"Saved signals.npz and summary.json to {args.out_dir}")


if __name__ == "__main__":
    main()
