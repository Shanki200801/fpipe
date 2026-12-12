"""Sanity benchmark for the L2 watermark layer: embed a TrustMark payload into real photos, then measure
(a) detection of marked images (clean, JPEG q75, resized 50%), and (b) false positives on unmarked images.

Usage: python tests/trustmark_check.py <dataset_dir> [n]
"""
import io
import sys
import warnings
from pathlib import Path

import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fpipe import layers  # noqa: F401,E402
from fpipe.core import REGISTRY, ImageInput  # noqa: E402
from trustmark import TrustMark  # noqa: E402

data = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
meta = pd.read_csv(data / "metadata.csv")
meta = meta[(meta.media == "image") & (meta.variant == "original")]
real = meta[meta.label == "real"].sample(n, random_state=1)
tm = TrustMark(verbose=False, model_type="Q")
layer = REGISTRY["watermark"]()


def to_bytes(im, fmt="PNG", **kw):
    b = io.BytesIO(); im.save(b, fmt, **kw); return b.getvalue()


def small(im, side=1024):
    im = im.convert("RGB"); s = side / max(im.size)
    return im.resize((round(im.size[0] * s), round(im.size[1] * s))) if s < 1 else im


hits = {"clean": 0, "jpeg75": 0, "resize50": 0}
fp = 0
for r in real.itertuples():
    base = small(Image.open(data / r.file))
    # unmarked image -> must not decode a watermark
    fp += layer.run(ImageInput(to_bytes(base), r.file)).verdict == "marked"
    marked = tm.encode(base, "FPIPE", MODE="text")
    variants = {
        "clean": to_bytes(marked),
        "jpeg75": to_bytes(marked, "JPEG", quality=75),
        "resize50": to_bytes(marked.resize((marked.size[0] // 2, marked.size[1] // 2))),
    }
    for k, b in variants.items():
        res = layer.run(ImageInput(b, r.file))
        hits[k] += res.verdict == "marked" and "FPIPE" in str(res.evidence.get("payload"))
print(f"n={n}")
print("detection of marked images:", {k: f"{v}/{n}" for k, v in hits.items()})
print(f"false positives on unmarked real images: {fp}/{n}")
