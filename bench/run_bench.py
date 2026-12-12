"""Benchmark layers on the WasItAI public split (originals + whatsapp/instagram/reshared copies).

Writes runs/scores_<layer>.csv (id,label,variant,score,ms) incrementally (restartable) and prints
AUROC + detection@1%FPR per variant. Threshold for @1%FPR is set on the REAL images of the same variant.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fpipe import layers  # noqa: F401,E402
from fpipe.core import REGISTRY, ImageInput  # noqa: E402
from fpipe.packs import PackStore  # noqa: E402


def tpr_at_fpr(y, s, fpr=0.01):
    real = np.sort(s[y == 0])
    if len(real) == 0:
        return float("nan")
    thr = np.quantile(real, 1 - fpr)
    return float((s[y == 1] > thr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", default="commfor")
    ap.add_argument("--data", default="data/wasitai")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", default="original,whatsapp,instagram,reshared")
    a = ap.parse_args()

    data = Path(a.data)
    meta = pd.read_csv(data / "metadata.csv")
    meta = meta[(meta.media == "image") & (meta.variant.isin(a.variants.split(",")))]
    if a.limit:
        # keep class balance when subsampling for smoke tests
        meta = pd.concat([g.head(a.limit) for _, g in meta.groupby(["label", "variant"])])
    layer = REGISTRY[a.layer](packs=PackStore())

    out = Path(a.out) / f"scores_{a.layer}.csv"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = set(pd.read_csv(out)["file"])
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["file", "id", "label", "variant", "generator", "score", "ms"])
    todo = meta[~meta.file.isin(done)]
    print(f"{len(meta)} images, {len(todo)} to score", flush=True)
    t0 = time.time()
    for i, row in enumerate(todo.itertuples()):
        p = data / row.file
        if not p.exists():
            continue
        r = layer.run(ImageInput(p.read_bytes(), row.file))
        w.writerow([row.file, row.id, row.label, row.variant, row.generator, "" if r.score is None else r.score, round(r.ms, 1)])
        if i % 25 == 0:
            f.flush()
            print(f"  {i}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    f.close()

    d = pd.read_csv(out).dropna(subset=["score"])
    d["y"] = (d.label == "ai").astype(int)
    print(f"\nlayer={a.layer}  n={len(d)}  mean latency={d.ms.mean():.0f} ms/img")
    print(f"{'variant':10s} {'n_ai':>5s} {'n_real':>6s} {'AUROC':>7s} {'TPR@1%FPR':>10s} {'TPR@5%FPR':>10s} {'acc@0.5':>8s}")
    for v, g in d.groupby("variant"):
        y, s = g.y.values, g.score.values
        auc = roc_auc_score(y, s) if len(set(y)) > 1 else float("nan")
        print(f"{v:10s} {int(y.sum()):5d} {int((1-y).sum()):6d} {auc:7.3f} {tpr_at_fpr(y,s,0.01):10.3f} {tpr_at_fpr(y,s,0.05):10.3f} {((s>=0.5)==y).mean():8.3f}")
    print("\nper-generator detection @ thr=0.5 (original variant):")
    g0 = d[(d.variant == "original") & (d.y == 1)]
    print(g0.groupby("generator").score.agg(n="count", det=lambda s: (s >= 0.5).mean(), mean="mean").sort_values("det").round(3).to_string())


if __name__ == "__main__":
    main()
