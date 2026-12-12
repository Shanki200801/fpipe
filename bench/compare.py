"""Compare layers on the SAME images (inner join over runs/scores_*.csv) + simple fusion (mean, max).

Usage: python bench/compare.py commfor bfree
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def tpr_at_fpr(y, s, fpr):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def boot_auc(y, s, n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if len(set(y[b])) > 1:
            vals.append(roc_auc_score(y[b], s[b]))
    return np.percentile(vals, [2.5, 97.5])


def main(layers):
    runs = Path(__file__).resolve().parent.parent / "runs"
    d = None
    for l in layers:
        x = pd.read_csv(runs / f"scores_{l}.csv").dropna(subset=["score"])
        x = x.rename(columns={"score": l, "ms": f"ms_{l}"})[["file", "id", "label", "variant", "generator", l, f"ms_{l}"]]
        d = x if d is None else d.merge(x[["file", l, f"ms_{l}"]], on="file")
    d["y"] = (d.label == "ai").astype(int)
    if len(layers) > 1:
        d["fuse_mean"] = d[layers].mean(axis=1)
        d["fuse_max"] = d[layers].max(axis=1)
    cols = layers + (["fuse_mean", "fuse_max"] if len(layers) > 1 else [])
    print(f"common images: {len(d)}  (ai={d.y.sum()}, real={(1-d.y).sum()})")
    for l in layers:
        print(f"  mean latency {l}: {d['ms_'+l].mean():.0f} ms")
    print(f"\n{'variant':10s} {'scorer':10s} {'AUROC':>6s} {'95% CI':>14s} {'TPR@1%':>7s} {'TPR@5%':>7s}")
    for v, g in d.groupby("variant"):
        y = g.y.values
        for c in cols:
            s = g[c].values
            lo, hi = boot_auc(y, s)
            print(f"{v:10s} {c:10s} {roc_auc_score(y, s):6.3f} [{lo:.3f},{hi:.3f}] {tpr_at_fpr(y,s,.01):7.3f} {tpr_at_fpr(y,s,.05):7.3f}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
