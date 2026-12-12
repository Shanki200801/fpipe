"""What the SHIPPED default threshold does: detection per generator and false positives per dataset.

Usage: python bench/default_report.py calibration/wasitai-fpr1.json calibration/combined-fpr1.json ...
"""
import json
import sys

import pandas as pd

SETS = {"wasitai-768": "runs/crop768/scores_commfor.csv", "defactify-432": "runs/defactify/scores_commfor.csv"}
for cal_path in sys.argv[1:]:
    thr = json.load(open(cal_path))["layers"]["commfor"]["threshold"]
    print(f"\n### {cal_path}  (threshold {thr:.4f})")
    for name, path in SETS.items():
        d = pd.read_csv(path).dropna(subset=["score"])
        d = d[d.variant == "original"]
        real, ai = d[d.label == "real"], d[d.label == "ai"]
        print(f"{name}: false positives {(real.score > thr).mean():.1%} of {len(real)} real; "
              f"detected {(ai.score > thr).mean():.1%} of {len(ai)} AI")
        g = ai.groupby("generator").score.agg(n="size", det=lambda s: (s > thr).mean()).sort_values("det")
        print("   " + "; ".join(f"{i} {r.det:.0%} ({int(r.n)})" for i, r in g.iterrows()))
