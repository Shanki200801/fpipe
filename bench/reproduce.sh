#!/usr/bin/env bash
# Score, calibrate and cross-test. Run `python bench/get_data.py` first.
set -euo pipefail
cd "$(dirname "$0")/.."
python bench/run_bench.py --layer commfor --data data/wasitai_crop768 --out runs/crop768 --variants original,jpeg70
python bench/run_bench.py --layer commfor --data data/defactify_crop432 --out runs/defactify --variants original,jpeg70
bash bench/calibrate_all.sh
