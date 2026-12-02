#!/usr/bin/env bash
# Full real-data workflow on recorded sessions listed in a manifest.
# Usage: scripts/run_all.sh configs/my_manifest.json results/run1
set -euo pipefail
cd "$(dirname "$0")/.."
MANIFEST="${1:?manifest}"; OUT="${2:?output dir}"
[ -d .venv ] && . .venv/bin/activate
mkdir -p "$OUT"
python -m ddosdetect check --manifest "$MANIFEST" | tee "$OUT/manifest_check.txt"
python -m ddosdetect evaluate --manifest "$MANIFEST" --out "$OUT" --seeds 42 43 44 45 46
python -m ddosdetect ablate --manifest "$MANIFEST" --out "$OUT" --seeds 42
python -m ddosdetect benchmark --manifest "$MANIFEST" --model "$OUT/bundle.joblib" --out "$OUT/pi_benchmark.json" "${@:3}"
echo "Results in $OUT"
