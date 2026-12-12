"""Synthetic manipulation benchmark for L5 (TruFor): pristine real photos vs three programmatic edits.

Edits (applied to a 512x512 center crop of a real photo, then saved lossless or JPEG q90):
  splice     - paste a random patch (20-35% of side) from a DIFFERENT photo
  copymove   - copy a patch to another location of the same image
  blur       - Gaussian-blur a region (crude object-removal / retouch)
This is a SYNTHETIC sanity test - not a substitute for a real forgery benchmark (CASIA, CocoGlide, ...).
Usage: python tests/tamper_check.py <dataset_dir> [n]
"""
import io
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fpipe import layers  # noqa: F401,E402
from fpipe.core import REGISTRY, ImageInput  # noqa: E402
from fpipe.packs import PackStore  # noqa: E402

data = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = random.Random(0)
meta = pd.read_csv(data / "metadata.csv")
real = meta[(meta.media == "image") & (meta.label == "real") & (meta.variant == "original")].sample(2 * n, random_state=0)
files = list(real.file)
S = 512


def crop(p):
    im = Image.open(data / p).convert("RGB")
    w, h = im.size
    if min(w, h) < S:
        return im.resize((S, S))
    l, t = ((w - S) // 2) // 8 * 8, ((h - S) // 2) // 8 * 8
    return im.crop((l, t, l + S, t + S))


def rect(side_frac):
    sz = int(S * side_frac)
    return rng.randint(0, S - sz), rng.randint(0, S - sz), sz


def splice(a, b):
    x, y, sz = rect(rng.uniform(0.2, 0.35)); px, py = rng.randint(0, S - sz), rng.randint(0, S - sz)
    a = a.copy(); a.paste(b.crop((px, py, px + sz, py + sz)), (x, y)); return a


def copymove(a, _):
    x, y, sz = rect(rng.uniform(0.2, 0.35)); px, py = rng.randint(0, S - sz), rng.randint(0, S - sz)
    a = a.copy(); a.paste(a.crop((px, py, px + sz, py + sz)), (x, y)); return a


def blur(a, _):
    x, y, sz = rect(rng.uniform(0.2, 0.35))
    a = a.copy(); a.paste(a.crop((x, y, x + sz, y + sz)).filter(ImageFilter.GaussianBlur(6)), (x, y)); return a


def enc(im, fmt):
    b = io.BytesIO()
    im.save(b, "PNG") if fmt == "png" else im.save(b, "JPEG", quality=90)
    return b.getvalue()


layer = REGISTRY["trufor"](config={"max_side": 1024}, packs=PackStore())
rows = []
for i in range(n):
    a, b = crop(files[i]), crop(files[n + i])
    for kind, fn in [("pristine", None), ("splice", splice), ("copymove", copymove), ("blur", blur)]:
        im = a if fn is None else fn(a, b)
        for fmt in ("png", "jpeg90"):
            r = layer.run(ImageInput(enc(im, "png" if fmt == "png" else "jpg"), f"{i}_{kind}"))
            rows.append(dict(kind=kind, fmt=fmt, score=r.score, ms=r.ms, note=r.notes))
d = pd.DataFrame(rows).dropna(subset=["score"])
print(f"n source photos={n}; scored={len(d)}; mean latency={d.ms.mean():.0f} ms")
for fmt in ("png", "jpeg90"):
    g = d[d.fmt == fmt]
    pr = g[g.kind == "pristine"].score.values
    thr = float(np.quantile(pr, 0.95))
    print(f"\n[{fmt}] pristine mean score={pr.mean():.3f}; threshold at 5% FPR = {thr:.3f}")
    for k in ("splice", "copymove", "blur"):
        t = g[g.kind == k].score.values
        y = np.r_[np.zeros(len(pr)), np.ones(len(t))]
        print(f"  {k:9s} AUROC={roc_auc_score(y, np.r_[pr, t]):.3f}  detected@5%FPR={(t > thr).mean():.2f}  mean score={t.mean():.3f}")
