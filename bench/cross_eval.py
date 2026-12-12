"""Honest transfer test: apply thresholds calibrated on one dataset to a DIFFERENT one.

Usage: python bench/cross_eval.py calibration.json layer=scores.csv [layer=scores.csv ...]
"""
import json
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

cal = json.load(open(sys.argv[1]))
print(f"calibration: {sys.argv[1]} (target FPR {cal['target_fpr']:.0%}, fitted on n={cal['n']})")
print(f"{'layer':10s} {'variant':10s} {'n_ai':>5s} {'n_real':>6s} {'AUROC':>6s} {'detected':>8s} {'false pos':>9s}")
for item in sys.argv[2:]:
    layer, path = item.split("=", 1)
    thr = cal["layers"][layer]["threshold"]
    d = pd.read_csv(path).dropna(subset=["score"])
    y = (d.label == "ai").astype(int)
    for v, g in d.groupby("variant"):
        yy, flag = y[g.index], g.score > thr
        print(f"{layer:10s} {v:10s} {int(yy.sum()):5d} {int((1-yy).sum()):6d} {roc_auc_score(yy, g.score):6.3f} "
              f"{flag[yy==1].mean():8.3f} {flag[yy==0].mean():9.3f}")
