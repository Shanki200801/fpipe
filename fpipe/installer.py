"""`fpipe install <pack>`: download model weights / vendor code from the authors' own sources, verify checksums."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from .packs import packs_dir

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"

# name -> install recipe. Weights are fetched from the original source; nothing is re-hosted here.
REGISTRY = {
    "commfor-384": {
        "hf": ("OwensLab/commfor-model-384", "model.safetensors"),
        "note": "MIT. Run tools/export_onnx.py afterwards for the torch-free ONNX backend.",
    },
    "bfree-504": {
        "git": ("https://github.com/grip-unina/B-Free.git", "B-Free"),
        "zip": ("https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip",
                "f3f53fa647848b16cf81c913f148a198", "B-Free/code/weights"),
        "link": ("code", "../../vendor/B-Free/code"),
    },
    "trufor": {
        "git": ("https://github.com/grip-unina/TruFor.git", "TruFor"),
        "zip": ("https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip",
                "7bee48f3476c75616c3c5721ab256ff8", "TruFor/test_docker"),
        "link": ("code", "../../vendor/TruFor/test_docker/src"),
    },
    "trustmark": {"pip": "trustmark", "prefetch": "from trustmark import TrustMark; TrustMark(verbose=False, model_type='Q')"},
}


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curl(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(6):  # resume on dropped connections
        r = subprocess.run(["curl", "-sL", "-C", "-", "--fail", "-o", str(dest), url])
        if r.returncode == 0:
            return
    raise RuntimeError(f"download failed: {url}")


def install(name: str):
    if name not in REGISTRY:
        raise SystemExit(f"unknown pack '{name}'. available: {', '.join(REGISTRY)}")
    r = REGISTRY[name]
    pack_dir = packs_dir() / name
    if "pip" in r:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", r["pip"]])
    if "prefetch" in r:  # download weights now, not in the middle of the first analysis
        subprocess.check_call([sys.executable, "-c", r["prefetch"]])
    if "hf" in r:
        from huggingface_hub import hf_hub_download

        repo, fn = r["hf"]
        dest = pack_dir / fn
        dest.unlink(missing_ok=True)
        shutil.copyfile(hf_hub_download(repo, fn), dest)  # copyfile: the HF cache file is read-only
    if "git" in r:
        url, d = r["git"]
        if not (VENDOR / d).exists():
            VENDOR.mkdir(exist_ok=True)
            subprocess.check_call(["git", "clone", "-q", "--depth", "1", url, str(VENDOR / d)])
    if "zip" in r:
        url, md5, dest = r["zip"]
        dest_dir = VENDOR / dest
        z = dest_dir / Path(url).name
        _curl(url, z)
        if _md5(z) != md5:
            z.unlink()
            raise RuntimeError(f"checksum mismatch for {url} (expected {md5})")
        subprocess.check_call(["unzip", "-qo", str(z), "-d", str(dest_dir)])
    if "link" in r:
        lnk, target = r["link"]
        p = pack_dir / lnk
        if p.is_symlink() or p.exists():
            p.unlink()
        p.symlink_to(target)
    print(f"installed {name}" + (f"  ({r['note']})" if r.get("note") else ""))
