"""`fpipe build`: turn a chosen set of layers into ONE self-contained classifier binary (PyInstaller).

    fpipe build --layers c2pa,metadata,commfor --policy commercial -o dist/my-classifier
    cat photo.jpg | ./dist/my-classifier

The binary embeds the pipeline, the optional calibration, the needed model packs (ONNX) and their license
notices. It contains no PyTorch, so only torch-free layers can be bundled; the others stay available through
the Python CLI / `fpipe serve`. License policy is enforced at BUILD time, and packs whose license forbids
redistribution are never embedded.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from . import layers  # noqa: F401
from .core import REGISTRY
from .packs import PackStore, check_license

BUNDLEABLE = {"c2pa", "metadata", "commfor", "verifyai"}
EXCLUDE = ["torch", "torchvision", "timm", "transformers", "trustmark", "safetensors", "lightning", "sklearn",
           "scipy", "pandas", "pyarrow", "onnx", "huggingface_hub", "matplotlib", "pytest"]

ENTRY = '''import argparse, json, os, sys
from pathlib import Path

def main():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    os.environ.setdefault("FPIPE_PACKS", str(base / "packs"))
    from fpipe.core import ImageInput
    from fpipe.pipeline import Pipeline

    ap = argparse.ArgumentParser(description="Layered image provenance classifier (built with fpipe)")
    ap.add_argument("files", nargs="*", help="image files; reads stdin when omitted")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--licenses", action="store_true", help="print third-party model licenses and exit")
    a = ap.parse_args()
    if a.licenses:
        print((base / "NOTICES.txt").read_text())
        return
    pipe = Pipeline.from_yaml(str(base / "pipeline.yaml"))
    built = pipe.build()
    if not a.files and sys.stdin.isatty():
        ap.error("pipe an image on stdin or pass file paths")
    out = []
    for p in a.files or ["-"]:
        data = sys.stdin.buffer.read() if p == "-" else Path(p).read_bytes()
        out.append(pipe.run(ImageInput(data, "<stdin>" if p == "-" else p), _built=built))
    print(json.dumps(out[0] if len(out) == 1 else out, indent=None if a.compact else 2))

main()
'''


def plan(layer_names, policy: str, store: PackStore):
    """Validate the selection. Returns (packs_to_embed, license_reports). Raises SystemExit with a reason."""
    unknown = [n for n in layer_names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown layer(s): {', '.join(unknown)}. available: {', '.join(sorted(REGISTRY))}")
    heavy = [n for n in layer_names if n not in BUNDLEABLE]
    if heavy:
        raise SystemExit(
            f"cannot bundle {', '.join(heavy)}: needs PyTorch and/or weights that are not ONNX-exported. "
            f"Bundleable: {', '.join(sorted(BUNDLEABLE))}. Use `fpipe analyze` or `fpipe serve` for the rest."
        )
    packs, reports = [], []
    for n in layer_names:
        need = REGISTRY[n].pack
        if not need:
            continue
        pack = store.get(need)
        if pack is None or not pack.file("model.onnx").exists():
            raise SystemExit(f"pack '{need}' is missing its ONNX model. Run: fpipe install {need} && "
                             f"python tools/export_onnx.py packs/{need}")
        lic = check_license(pack, policy)
        if not lic["allowed"]:
            raise SystemExit("; ".join(lic["warnings"]))
        if pack.license.redistribution is not True:
            raise SystemExit(f"pack '{need}' ({pack.license.spdx}) may not be redistributed, so it is not embedded")
        packs.append(pack)
        reports.append(lic)
    return packs, reports


def build(layer_names, output: str, policy: str = "personal", calibration: str | None = None, combine: str = "rules",
          review_calibration: str | None = None):
    store = PackStore()
    packs, reports = plan(layer_names, policy, store)
    out = Path(output).resolve()
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        data = t / "data"
        data.mkdir()
        cfg = {"pipeline": out.name, "license_policy": policy, "layers": list(layer_names),
               "stop_early_on": ["c2pa"], "combine": combine}
        if calibration:
            shutil.copy(calibration, data / "calibration.json")
            cfg["calibration"] = "calibration.json"
        if review_calibration:
            shutil.copy(review_calibration, data / "review.json")
            cfg["review_calibration"] = "review.json"
        (data / "pipeline.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        notices = [f"{p.name}@{p.version}: {p.license.spdx}. {p.license.source_url}. {p.license.notes}" for p in packs]
        online = ("\nverifyai layer: UPLOADS each image to Google's Verify AI API (Google Cloud terms; may be billed)."
                  if "verifyai" in layer_names else "")
        (data / "NOTICES.txt").write_text(
            "Third-party models embedded in this binary:\n" + ("\n".join(notices) or "(none)") +
            "\nAlso uses c2pa (Apache-2.0/MIT), ONNX Runtime (MIT), NumPy (BSD), Pillow (MIT-CMU), PyYAML (MIT)." + online + "\n")
        for p in packs:
            d = data / "packs" / p.name
            d.mkdir(parents=True)
            for f in ("pack.toml", "model.onnx"):
                shutil.copy(p.file(f), d / f)
        (t / "entry.py").write_text(ENTRY)
        cmd = [sys.executable, "-m", "PyInstaller", "--onefile", "--clean", "--noconfirm", "--log-level", "ERROR",
               "--name", out.name, "--distpath", str(out.parent), "--workpath", str(t / "work"), "--specpath", str(t),
               "--paths", str(Path(__file__).resolve().parent.parent),
               "--collect-all", "c2pa", "--collect-binaries", "onnxruntime", "--collect-submodules", "fpipe"]
        for f in ("pipeline.yaml", "NOTICES.txt", "calibration.json", "review.json"):
            if (data / f).exists():
                cmd += ["--add-data", f"{data / f}:."]
        if packs:
            cmd += ["--add-data", f"{data / 'packs'}:packs"]
        for m in EXCLUDE:
            cmd += ["--exclude-module", m]
        subprocess.check_call(cmd + [str(t / "entry.py")])
    if "verifyai" in layer_names:
        print("  note: verifyai uploads each image to Google and needs FPIPE_GCP_PROJECT at run time")
    size = out.stat().st_size / 1e6
    print(f"built {out}  ({size:.0f} MB)  layers={','.join(layer_names)}  policy={policy}")
    for r in reports:
        for w in r["warnings"]:
            print("  " + w)
    return out
