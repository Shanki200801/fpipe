"""Calibration + learned fusion for scored layers.

`fit()` reads per-layer score CSVs (from bench/run_bench.py), and produces a calibration JSON:
  * per-layer thresholds set so only `target_fpr` of REAL images are flagged
  * a logistic-regression fusion over logit(scores), with a threshold at the same target FPR
  * group-aware cross-validation (all variants of one source image stay in one fold) so the reported
    numbers are out-of-sample, not training fit.
Applying a calibration needs only numpy (no sklearn).
"""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import math
from pathlib import Path
from typing import Dict, List

import numpy as np


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _thr_at_fpr(y, s, fpr):
    return float(np.quantile(s[y == 0], 1 - fpr))


def _tpr(y, s, thr):
    return float((s[y == 1] > thr).mean())


def apply_fusion(cal: dict, scores: Dict[str, float]):
    """Return (p, flagged) for a fusion block, or None if a feature is missing."""
    f = cal.get("fusion")
    if not f:
        return None
    feats = f["features"]
    if any(scores.get(k) is None for k in feats):
        return None
    z = f["bias"] + sum(w * float(_logit(scores[k])) for w, k in zip(f["weights"], feats))
    p = 1.0 / (1.0 + math.exp(-z))
    return p, p > f["threshold"]


def fit(score_csvs: Dict[str, str], target_fpr: float = 0.01, folds: int = 5, seed: int = 0) -> dict:
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    layers = list(score_csvs)
    d = None
    for l, path in score_csvs.items():
        parts = []
        for k, one in enumerate(str(path).split(",")):
            part = pd.read_csv(one).dropna(subset=["score"])[["file", "id", "label", "variant", "score"]]
            part["file"] = f"{k}:" + part["file"]  # keep datasets distinct when joining layers
            parts.append(part)
        x = pd.concat(parts)
        x = x.rename(columns={"score": l})
        d = x if d is None else d.merge(x[["file", l]], on="file")
    y = (d.label == "ai").astype(int).values
    X = np.column_stack([_logit(d[l].values) for l in layers])
    groups = d["id"].values
    out: dict = {"target_fpr": target_fpr, "n": int(len(d)), "n_ai": int(y.sum()), "layers": {}, "cv": {}}

    for i, l in enumerate(layers):
        s = d[l].values
        out["layers"][l] = {"threshold": _thr_at_fpr(y, s, target_fpr)}

    # out-of-fold evaluation (thresholds + fusion fit on train folds only)
    gkf = GroupKFold(n_splits=min(folds, len(set(groups))))
    oof = {k: np.zeros(len(y)) for k in layers + ["fusion"]}
    flag = {k: np.zeros(len(y), dtype=bool) for k in layers + ["fusion"]}
    for tr, te in gkf.split(X, y, groups):
        for i, l in enumerate(layers):
            thr = _thr_at_fpr(y[tr], d[l].values[tr], target_fpr)
            oof[l][te] = d[l].values[te]
            flag[l][te] = d[l].values[te] > thr
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
        ztr = lr.decision_function(X[tr]); thr = _thr_at_fpr(y[tr], ztr, target_fpr)
        zte = lr.decision_function(X[te]); oof["fusion"][te] = zte; flag["fusion"][te] = zte > thr
    for k in layers + ["fusion"]:
        out["cv"][k] = {
            "auroc": float(roc_auc_score(y, oof[k])),
            f"tpr@{target_fpr:.0%}fpr": float(flag[k][y == 1].mean()),
            "achieved_fpr": float(flag[k][y == 0].mean()),
        }

    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)
    z = lr.decision_function(X)
    out["fusion"] = {
        "features": layers,
        "weights": [float(w) for w in lr.coef_[0]],
        "bias": float(lr.intercept_[0]),
        "threshold": float(1 / (1 + math.exp(-_thr_at_fpr(y, z, target_fpr)))),
    }
    return out


def save(cal: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cal, indent=2))


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())
