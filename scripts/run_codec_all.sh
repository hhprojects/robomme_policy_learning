#!/usr/bin/env bash
# Stage 3.1 on every saved attempt: codec signals + plots per attempt, then a summary table.
# Run from robomme_policy_learning/. Progress goes to <out>/batch.log; each attempt also has its own run.log.
set -euo pipefail

PY=${PY:-../../.venv-codec/bin/python}
FRAMES=${FRAMES:-../results/baseline/full_run/frames}
OUT=${OUT:-../results/codec}
mkdir -p "$OUT"

files=("$FRAMES"/*.npz)
total=${#files[@]}
i=0
for f in "${files[@]}"; do
    i=$((i + 1))
    name=$(basename "$f" .npz)
    mkdir -p "$OUT/$name"
    echo "[$(date +%H:%M:%S)] ($i/$total) $name" | tee -a "$OUT/batch.log"
    "$PY" scripts/codec_signals.py "$f" "$OUT/$name" > "$OUT/$name/run.log" 2>&1
    "$PY" scripts/plot_codec_signals.py "$f" "$OUT/$name" >> "$OUT/$name/run.log" 2>&1
    grep -E "I-frames at|ms/frame" "$OUT/$name/run.log" | sed 's/^/    /' | tee -a "$OUT/batch.log"
done

echo "[$(date +%H:%M:%S)] all $total done, summarising" | tee -a "$OUT/batch.log"
"$PY" scripts/summarize_codec_signals.py "$OUT" | tee -a "$OUT/batch.log"
