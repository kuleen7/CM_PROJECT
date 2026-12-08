#!/usr/bin/env bash
# One command: generate the frozen test set -> integrity checks -> evaluate every system -> report.
# Usage: bash run_all.sh [ASR_PROFILE]     (indic-open on a small GPU; whisper-large-v3 / pyannote on Kaggle)
set -euo pipefail
ASR=${1:-indic-open}
PY=${PYTHON:-python}
export TQDM_DISABLE=${TQDM_DISABLE:-1}

# 1. data (skipped if present)
$PY scripts/fetch_data.py

# 2. frozen test set (seeded, see PREREG.md)
$PY -m clinicmix.generate --name test_v1 --split test --overlap 0.15 0.6 --per-cell 2 --seed 2026

# 3. integrity checks: do the mixes leak speaker identity through silence or channel?
$PY scripts/run_checks.py --split test --out results/checks.json

# 4. all systems (2x2 cleaning grid + floor + upper bound)
$PY -m clinicmix.evaluate --mix test_v1 --asr "$ASR" --tag "test_v1_$ASR"

# 5. tables, figures, H1 verdict
$PY -m clinicmix.report "test_v1_$ASR" --snr-high 6
