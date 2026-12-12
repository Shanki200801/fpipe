"""Resolution-controlled eval set: center-crop every ORIGINAL to SxS with no resampling (offsets snapped to the
8px JPEG grid), saved lossless. Removes the megapixel shortcut (real=12MP vs AI~1MP in the WasItAI public split)."""
import sys, pandas as pd
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS=None  # trusted CC dataset; pipeline keeps the guard
S=int(sys.argv[1]) if len(sys.argv)>1 else 768
src=Path("data/wasitai"); dst=Path(f"data/wasitai_crop{S}"); (dst/"images").mkdir(parents=True,exist_ok=True)
m=pd.read_csv(src/"metadata.csv"); m=m[(m.media=="image")&(m.variant=="original")].copy()
keep=[]
for r in m.itertuples():
    im=Image.open(src/r.file); w,h=im.size
    if w<S or h<S: continue
    l=((w-S)//2)//8*8; t=((h-S)//2)//8*8
    im.convert("RGB").crop((l,t,l+S,t+S)).save(dst/"images"/(r.id+".png")); keep.append(r.Index)
k=m.loc[keep].copy(); k["file"]="images/"+k["id"]+".png"; k.to_csv(dst/"metadata.csv",index=False)
print("kept",len(k),"of",len(m)); print(k.groupby("label").size().to_dict())
