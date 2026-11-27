"""SigLIP token check for the layer 1 gate: does skipping a frame lose anything the model would see?

For every saved attempt, runs SigLIP on each front frame exactly as add_buffer does (scale to
[-1, 1], resize_with_pad to 224, the checkpoint's own SigLIP, mean-pool to 4x4 = 16 memory tokens), then
uses the keep masks from save_gate_masks.py to score each gate and threshold:

  (similarities use tokens centred on the attempt's mean token; raw cosine is ~0.99+ for any pair)
  standin_sim        mean token cosine between a skipped frame and the kept frame standing in for it
  standin_worst_p5   5th percentile, over skipped frames, of the WORST token's cosine (one region changed)
  mem_cover          memory FrameSamp builds every 16 frames (32 frames, from kept frames only):
                     each past frame's best match in memory (mean token cosine), averaged
  mem_cover_p5       the same, 5th percentile (the least well remembered moments)
  mem_adjacent_sim   similarity between neighbouring memory slots (high = repeated, wasted slots)
Plus reference.csv: how similar consecutive frames are, and frames that look the same in pixels,
so the numbers above have a scale.

  uv run scripts/siglip_check.py --frames-dir <dir> --masks gate_masks.npz --out runs/siglip_check
  (--only NAME for one attempt; --reuse to skip SigLIP and reuse saved tokens)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

BUDGET = 32
STEP = 16
BATCH = 64     # fixed batch size: one compile
SAME = 0.5     # largest-block pixel difference treated as the same picture


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def even_sampling_indices(step_idx: int, token_budget: int) -> list[int]:
    """Same as mme_vla_suite.shared.data_utils.even_sampling_indices."""
    if step_idx < token_budget:
        return list(range(step_idx + 1))
    return np.linspace(0, step_idx, token_budget, dtype=np.int32).tolist()


def resize_with_pad(images, height: int, width: int):
    """openpi.shared.image_tools.resize_with_pad (float path), copied: that module imports torch."""
    import jax
    import jax.numpy as jnp

    cur_height, cur_width = images.shape[1:3]
    ratio = max(cur_width / width, cur_height / height)
    rh, rw = int(cur_height / ratio), int(cur_width / ratio)
    resized = jax.image.resize(images, (images.shape[0], rh, rw, images.shape[3]),
                               method=jax.image.ResizeMethod.LINEAR).clip(-1.0, 1.0)
    h0, rem_h = divmod(height - rh, 2)
    w0, rem_w = divmod(width - rw, 2)
    return jnp.pad(resized, ((0, 0), (h0, h0 + rem_h), (w0, w0 + rem_w), (0, 0)), constant_values=-1.0)


def make_encoder(config: str, ckpt_dir: str):
    """SigLIP from the trained FrameSamp+Modul checkpoint, called the way add_buffer calls it.

    Builds only SigLIP (PaliGemma.img, same settings as history_pi0) and loads its weights from the
    checkpoint, instead of loading the whole policy. openpi's typing module imports torch only for a
    type name, so a stand-in torch module (this process only) avoids needing PyTorch.
    """
    import pathlib
    import sys
    import types

    if "torch" not in sys.modules:
        stub = types.ModuleType("torch")
        stub.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = stub

    import flax.nnx as nnx
    import flax.nnx.bridge as nnx_bridge
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from flax import traverse_util

    from mme_vla_suite.shared.data_utils import pool_tokens_to_size
    from openpi.models import siglip as _siglip

    img = nnx_bridge.ToNNX(_siglip.Module(num_classes=2048, variant="So400m/14", pool_type="none",
                                          scan=True, dtype_mm="bfloat16"))
    img.lazy_init(jnp.ones((1, 224, 224, 3)), train=False, rngs=nnx.Rngs(0))

    params_path = (pathlib.Path(ckpt_dir) / "params").resolve()
    with ocp.PyTreeCheckpointer() as ckptr:
        item = {"params": ckptr.metadata(params_path)["params"]}
        params = ckptr.restore(params_path, ocp.args.PyTreeRestore(
            item=item, restore_args=jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), item)))["params"]
    flat = traverse_util.flatten_dict(params)
    if all(k[-1] == "value" for k in flat):
        flat = {k[:-1]: v for k, v in flat.items()}
    img_params = traverse_util.unflatten_dict({k[2:]: v for k, v in flat.items() if k[:2] == ("PaliGemma", "img")})
    log(f"  loaded {len(traverse_util.flatten_dict(img_params))} SigLIP weight arrays from {params_path}")
    graph_def, state = nnx.split(img)
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, img_params))
    model = nnx.merge(graph_def, state)
    del params, flat

    @jax.jit
    def vision_encode(x):                                         # (b, 1, 224, 224, 3), like model.vision_encode
        out, _ = model(x[:, 0], train=False)
        return out[:, None]

    def run(frames: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(frames), BATCH):
            x = frames[i:i + BATCH]
            m = len(x)
            if m < BATCH:
                x = np.concatenate([x, np.zeros((BATCH - m, *x.shape[1:]), x.dtype)])
            x = jnp.asarray(x.astype(np.float32) / 255.0 * 2.0 - 1.0)
            x = resize_with_pad(x, 224, 224)
            emb = vision_encode(x[:, None])                     # (b, 1, 256, 2048)
            pooled = pool_tokens_to_size(emb, 16)[:, 0]         # (b, 16, 2048)
            out.append(np.asarray(jax.device_get(pooled), np.float32)[:m])
        return np.concatenate(out)

    return run


def block_diff(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a - b)
    h, w = d.shape
    return float(d.reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3)).max())


def gray(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def score(keep: np.ndarray, S: np.ndarray, U: np.ndarray, S_raw: np.ndarray) -> dict:
    n = len(keep)
    kept_idx = np.flatnonzero(keep)
    rep = np.maximum.accumulate(np.where(keep, np.arange(n), 0))
    skipped = np.flatnonzero(~keep)
    if len(skipped):
        sim = S[skipped, rep[skipped]]
        sim_raw = S_raw[skipped, rep[skipped]]
        worst = (U[skipped] * U[rep[skipped]]).sum(-1).min(-1)
    else:
        sim = worst = sim_raw = np.ones(1, np.float32)
    cover, adj = [], []
    for t in list(range(STEP - 1, n, STEP)) or [n - 1]:
        stored = kept_idx[kept_idx <= t]
        mem = stored[even_sampling_indices(len(stored) - 1, BUDGET)]
        cover.append(S[: t + 1][:, mem].max(axis=1))
        if len(mem) > 1:
            adj.append(S[mem[:-1], mem[1:]].mean())
    cover = np.concatenate(cover)
    return {"skip_share": round(1 - keep.mean(), 4),
            "standin_sim": round(float(sim.mean()), 4), "standin_sim_raw": round(float(sim_raw.mean()), 5),
            "standin_worst_p5": round(float(np.percentile(worst, 5)), 4),
            "mem_cover": round(float(cover.mean()), 4), "mem_cover_p5": round(float(np.percentile(cover, 5)), 4),
            "mem_adjacent_sim": round(float(np.mean(adj)), 4) if adj else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only")
    ap.add_argument("--config", default="mme_vla_suite")
    ap.add_argument("--ckpt-dir", default="runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999")
    ap.add_argument("--reuse", action="store_true", help="load tokens saved by an earlier run")
    args = ap.parse_args()
    (args.out / "tokens").mkdir(parents=True, exist_ok=True)

    masks = np.load(args.masks)
    keys = {}
    for k in masks.files:
        name, method, thr = k.split("|")
        keys.setdefault(name, []).append((method, float(thr), k))
    files = sorted(args.frames_dir.glob("*.npz"))
    files = [f for f in files if f.stem in keys and (not args.only or f.stem == args.only)]
    log(f"{len(files)} attempts, {len(masks.files)} masks")

    encoder = None
    rows, refs = [], []
    t_all = time.perf_counter()
    for i, f in enumerate(files, 1):
        t0 = time.perf_counter()
        name = f.stem
        frames = np.load(f)["images"]
        n = len(frames)
        tok_file = args.out / "tokens" / f"{name}.npy"
        if args.reuse and tok_file.exists():
            T = np.load(tok_file).astype(np.float32)
        else:
            if encoder is None:
                log(f"Loading the policy checkpoint {args.ckpt_dir} for its SigLIP (first batch also compiles)")
                encoder = make_encoder(args.config, args.ckpt_dir)
            T = encoder(frames)
            np.save(tok_file, T.astype(np.float16))
        enc_s = time.perf_counter() - t0

        # Raw cosine between SigLIP tokens is ~0.99+ for almost any pair (a large shared component), so
        # scores use tokens centred on this attempt's mean token: only what changes between frames counts.
        R = T / np.linalg.norm(T, axis=-1, keepdims=True)
        S_raw = (R.reshape(n, -1) @ R.reshape(n, -1).T) / 16
        Tc = T - T.mean(axis=0, keepdims=True)
        U = Tc / np.maximum(np.linalg.norm(Tc, axis=-1, keepdims=True), 1e-6)   # (n, 16, 2048), unit tokens
        X = U.reshape(n, -1)
        S = (X @ X.T) / 16                                      # mean token cosine, (n, n)

        # Reference scale: consecutive frames, and consecutive frames that look the same in pixels.
        g = gray(frames)
        same = np.array([block_diff(g[t], g[t - 1]) <= SAME for t in range(1, n)])
        cons = S[np.arange(1, n), np.arange(n - 1)]
        cons_worst = (U[1:] * U[:-1]).sum(-1).min(-1)
        refs.append({"attempt": name, "frames": n, "consecutive_sim_median": round(float(np.median(cons)), 4),
                     "consecutive_worst_median": round(float(np.median(cons_worst)), 4),
                     "consecutive_worst_p5": round(float(np.percentile(cons_worst, 5)), 4),
                     "same_picture_pairs": int(same.sum()),
                     "same_picture_worst_min": round(float(cons_worst[same].min()), 4) if same.any() else None,
                     "sim_16_apart_median": round(float(np.median(S[np.arange(16, n), np.arange(n - 16)])), 4)
                     if n > 16 else None})

        base = {"attempt": name, "task": name.rsplit("_ep", 1)[0], "frames": n}
        rows.append({**base, "method": "none", "threshold": 0, **score(np.ones(n, bool), S, U, S_raw)})
        for method, thr, k in sorted(keys[name]):
            rows.append({**base, "method": method, "threshold": thr, **score(masks[k], S, U, S_raw)})
        at8 = next(r for r in rows[::-1] if r["attempt"] == name and r["method"] == "codec" and r["threshold"] == 8)
        log(f"({i}/{len(files)}) {name}: {n} frames, SigLIP {enc_s:.1f} s | consecutive sim "
            f"{refs[-1]['consecutive_sim_median']:.3f} | codec 8: skip {100 * at8['skip_share']:.0f}%, "
            f"stand-in sim {at8['standin_sim']:.3f}, worst-token p5 {at8['standin_worst_p5']:.3f}")

    for fname, data in (("sweep.csv", rows), ("reference.csv", refs)):
        with open(args.out / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    summary = []
    for method, thr in sorted({(r["method"], r["threshold"]) for r in rows}, key=lambda k: (k[0] != "none", k)):
        rs = [r for r in rows if (r["method"], r["threshold"]) == (method, thr)]
        summary.append({"method": method, "threshold": thr, **{
            c: round(float(np.mean([r[c] for r in rs if r[c] is not None])), 4)
            for c in ("skip_share", "standin_sim", "standin_sim_raw", "standin_worst_p5", "mem_cover", "mem_cover_p5", "mem_adjacent_sim")}})
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print()
    hdr = list(summary[0])
    print(" ".join(f"{h:>17}" for h in hdr))
    for r in summary:
        print(" ".join(f"{str(r[h]):>17}" for h in hdr))
    ref_cols = ["consecutive_sim_median", "consecutive_worst_median", "consecutive_worst_p5", "sim_16_apart_median"]
    print("\nreference (mean over attempts):",
          {c: round(float(np.mean([r[c] for r in refs if r[c] is not None])), 4) for c in ref_cols})
    log(f"Done in {time.perf_counter() - t_all:.0f} s. Wrote summary.csv, sweep.csv, reference.csv to {args.out}")


if __name__ == "__main__":
    main()
