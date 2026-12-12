#!/usr/bin/env bash
# Calibrate the commfor layer on each dataset and on both, then test each calibration on the OTHER dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
W=runs/crop768/scores_commfor.csv     # WasItAI public split, 768px crops, 2026 generators
D=runs/defactify/scores_commfor.csv   # Defactify, 432px crops, SD2.1 / SDXL / SD3 / Midjourney v6
for t in 1 5; do
  fpr=0.0$t
  fpipe calibrate "commfor=$W" --target-fpr "$fpr" -o "calibration/wasitai-fpr$t.json" >/dev/null
  fpipe calibrate "commfor=$D" --target-fpr "$fpr" -o "calibration/defactify-fpr$t.json" >/dev/null
  echo "=============== combined fit, target FPR $t%"
  fpipe calibrate "commfor=$W,$D" --target-fpr "$fpr" -o "calibration/combined-fpr$t.json"
  echo "--- fit on wasitai, tested on defactify"
  python bench/cross_eval.py "calibration/wasitai-fpr$t.json" "commfor=$D"
  echo "--- fit on defactify, tested on wasitai"
  python bench/cross_eval.py "calibration/defactify-fpr$t.json" "commfor=$W"
  echo "--- combined threshold on each dataset (in-sample)"
  python bench/cross_eval.py "calibration/combined-fpr$t.json" "commfor=$W"
  python bench/cross_eval.py "calibration/combined-fpr$t.json" "commfor=$D"
done
python - <<'PY'
import glob, json
for f in sorted(glob.glob("calibration/*.json")):
    print(f, "threshold =", round(json.load(open(f))["layers"]["commfor"]["threshold"], 4))
PY
