"""Build a resolution-controlled evaluation set from the Defactify parquet shards.

Real = MS-COCO photos, fake = SD2.1 / SDXL / SD3 / DALL-E 3 / Midjourney v6. Every image is center-cropped to SxS
WITHOUT resampling (8px grid) and saved lossless, so size/format cannot be a shortcut. Images smaller than S are
dropped (this removes the 270px DALL-E 3 images, so DALL-E 3 is largely absent - reported, not hidden).
"""
import io
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

S = int(sys.argv[1]) if len(sys.argv) > 1 else 448
PER_FAKE_GEN, N_REAL = int(sys.argv[2]) if len(sys.argv) > 2 else 150, int(sys.argv[3]) if len(sys.argv) > 3 else 600
GEN = {1: "sd2.1", 2: "sdxl", 3: "sd3", 4: "dalle3", 5: "midjourney-v6"}
src = Path("data/ext/Defactify_Image_Dataset/data")
dst = Path(f"data/defactify_crop{S}")
(dst / "images").mkdir(parents=True, exist_ok=True)

rows, counts = [], {}
for shard in sorted(src.glob("test-*.parquet")):
    pf = pq.ParquetFile(shard)
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=["Image", "Label_B"]).to_pandas()
        for i, r in enumerate(df.itertuples()):
            b = int(r.Label_B)
            quota = N_REAL if b == 0 else PER_FAKE_GEN
            if counts.get(b, 0) >= quota:
                continue
            im = Image.open(io.BytesIO(r.Image["bytes"]))
            w, h = im.size
            if w < S or h < S:
                continue
            l, t = ((w - S) // 2) // 8 * 8, ((h - S) // 2) // 8 * 8
            iid = f"d{shard.stem[-14:-9]}g{g}i{i}"
            im.convert("RGB").crop((l, t, l + S, t + S)).save(dst / "images" / f"{iid}.png")
            counts[b] = counts.get(b, 0) + 1
            rows.append(dict(file=f"images/{iid}.png", id=iid, media="image", label="real" if b == 0 else "ai",
                             variant="original", generator=None if b == 0 else GEN[b], source="defactify"))
    if all(counts.get(b, 0) >= (N_REAL if b == 0 else PER_FAKE_GEN) for b in [0, 1, 2, 3, 5]):
        break
pd.DataFrame(rows).to_csv(dst / "metadata.csv", index=False)
print("kept", len(rows), {("real" if k == 0 else GEN[k]): v for k, v in sorted(counts.items())})
