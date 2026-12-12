"""L5: TruFor image forgery detection + localisation (Guillaro et al., CVPR 2023).

LICENSE: GRIP-UNINA nonprofit/informational only (pack declares commercial_use=false).
Authors' code is imported from vendor/TruFor (not copied). Outputs a global integrity score, a pixel
localisation map and a confidence map. The map is saved as a PNG heatmap when `heatmap_dir` is configured.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from ..core import ImageInput, Layer, LayerResult, register

_MODELS: dict = {}
_LOCK = threading.Lock()


def _load(pack):
    key = str(pack.path)
    with _LOCK:
        if key in _MODELS:
            return _MODELS[key]
        import torch

        src = (pack.path / pack.meta.get("code_dir", "code")).resolve()
        sys.path.insert(0, str(src))
        from config import _C as cfg  # type: ignore
        from models.cmx.builder_np_conf import myEncoderDecoder  # type: ignore

        torch.set_num_threads(int(os.environ.get("FPIPE_THREADS", "12")))
        cfg.defrost()
        cfg.merge_from_file(str(src / "trufor.yaml"))
        cfg.freeze()
        model = myEncoderDecoder(cfg=cfg)
        # The authors' checkpoint pickles numpy scalars, which torch's safe loader rejects. Only load it from the
        # checksum-verified file that `fpipe install trufor` downloads (md5 checked against the published value).
        ck = torch.load(str(pack.file(pack.meta["weights"])), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        _MODELS[key] = model
        return model


@register
class TruForLayer(Layer):
    name = "trufor"
    description = "TruFor: manipulation/forgery detection + localisation heatmap. Non-commercial license."
    pack = "trufor"
    cost = 9

    def analyze(self, img: ImageInput) -> LayerResult:
        pack = self.packs.get(self.config.get("pack", self.pack)) if self.packs else None
        if pack is None:
            return LayerResult(self.name, "unavailable", notes=[f"pack '{self.pack}' not installed"])
        import numpy as np
        import torch
        from PIL import Image
        from torch.nn import functional as F

        model = _load(pack)
        im = img.rgb
        max_side = int(self.config.get("max_side", 1024))  # CPU budget; downscaling weakens low-level traces
        notes = []
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(8, round(im.size[0] * s)), max(8, round(im.size[1] * s))), Image.LANCZOS)
            notes.append(f"downscaled to {im.size} for CPU budget")
        x = torch.tensor(np.asarray(im).transpose(2, 0, 1), dtype=torch.float).unsqueeze(0) / 256.0
        with torch.inference_mode():
            pred, conf, det, _ = model(x)
        score = torch.sigmoid(det).item() if det is not None else None
        pmap = F.softmax(torch.squeeze(pred, 0), dim=0)[1].cpu().numpy()
        thr = float(self.config.get("threshold", pack.meta.get("threshold", 0.5)))
        area = float((pmap > 0.5).mean())
        ev = {"integrity_score": None if score is None else round(score, 4), "flagged_area_frac": round(area, 4),
              "threshold": thr, "analysed_size": list(im.size)}
        hd = self.config.get("heatmap_dir")
        if hd:
            Path(hd).mkdir(parents=True, exist_ok=True)
            out = Path(hd) / (Path(img.name).stem + "_trufor.png")
            Image.fromarray((pmap * 255).astype("uint8")).save(out)
            ev["heatmap_file"] = str(out)
        verdict = "edited" if (score is not None and score >= thr) else "no_signal"
        return LayerResult(self.name, verdict, score=score, evidence=ev, notes=notes)
