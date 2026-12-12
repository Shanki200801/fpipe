"""Add recompressed variants to an evaluation set (simulates re-sharing): JPEG at a fixed quality.

Usage: python bench/make_variants.py data/wasitai_crop768 --jpeg 70
Appends rows with variant="jpeg70" to metadata.csv (originals are untouched).
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--jpeg", type=int, default=70)
a = ap.parse_args()
d = Path(a.dir)
m = pd.read_csv(d / "metadata.csv")
name = f"jpeg{a.jpeg}"
m = m[m.variant != name]
base = m[m.variant == "original"].copy()
(d / f"images_{name}").mkdir(exist_ok=True)
files = []
for r in base.itertuples():
    out = f"images_{name}/{r.id}.jpg"
    Image.open(d / r.file).convert("RGB").save(d / out, "JPEG", quality=a.jpeg)
    files.append(out)
base["file"], base["variant"] = files, name
pd.concat([m, base]).to_csv(d / "metadata.csv", index=False)
print(f"added {len(base)} {name} images to {d}")
