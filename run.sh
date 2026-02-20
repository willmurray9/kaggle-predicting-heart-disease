#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

PYTHON="$DIR/venv/bin/python"
KAGGLE="$DIR/venv/bin/kaggle"
LOG="$DIR/output.log"

echo "=== Run started at $(date) ===" | tee "$LOG"

"$PYTHON" -u "$DIR/train_and_predict.py" 2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "=== Training finished at $(date) ===" | tee -a "$LOG"

if [ -f "$DIR/submission.csv" ]; then
    echo "Submitting to Kaggle..." | tee -a "$LOG"
    "$KAGGLE" competitions submit \
        -c playground-series-s6e2 \
        -f "$DIR/submission.csv" \
        -m "v2: original data + seed avg + rank avg + stacking" 2>&1 | tee -a "$LOG"
    echo "=== Kaggle submission done at $(date) ===" | tee -a "$LOG"
fi
