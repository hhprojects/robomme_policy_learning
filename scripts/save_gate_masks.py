"""Save which frames each gate keeps, so the SigLIP token check on NSCC can use them.

  python scripts/save_gate_masks.py <frames_dir> <codec_dir> <out.npz>
Keys are "<attempt>|<method>|<threshold>", values are boolean keep masks (clean frames).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gate_test import gate_codec, gate_pixel, gray  # noqa: E402

THRESHOLDS = [2, 4, 8, 16, 32]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("codec_dir", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    masks = {}
    for f in sorted(args.frames_dir.glob("*.npz")):
        name = f.stem
        s = np.load(args.codec_dir / name / "signals.npz")
        change = s["residual"] + s["motion"]
        g = gray(np.load(f)["images"])
        for thr in THRESHOLDS:
            masks[f"{name}|codec|{thr}"] = gate_codec(change, thr)
            masks[f"{name}|pixel|{thr}"] = gate_pixel(g, thr)
        print(name, len(g), "frames", flush=True)
    np.savez_compressed(args.out, **masks)
    print(f"wrote {len(masks)} masks to {args.out}")


if __name__ == "__main__":
    main()
