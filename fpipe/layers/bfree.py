"""L4: B-Free (Guillaro et al., CVPR 2025). DINOv2 ViT-B/14+reg4, 5x504 crops on the full-res image.

LICENSE: GRIP-UNINA custom license - nonprofit / informational use only, attribution required.
The pack declares commercial_use=false, so `license_policy: commercial` refuses this layer.
The authors' code is imported from vendor/B-Free/code (not copied into this repo).
"""
from __future__ import annotations

import math
import os
import sys
import threading

from ..core import ImageInput, Layer, LayerResult, register

_MODELS: dict = {}
_LOCK = threading.Lock()


def _load(pack):
    key = str(pack.path)
    with _LOCK:
        if key in _MODELS:
            return _MODELS[key]
        import torch

        code = pack.path / pack.meta.get("code_dir", "code")
        sys.path.insert(0, str(code.resolve()))
        from networks import get_network, load_weights  # type: ignore

        torch.set_num_threads(int(os.environ.get("FPIPE_THREADS", "12")))
        arch = pack.meta["arch"]
        model = load_weights(get_network(arch), str(pack.file(pack.meta["weights"])))
        model.eval()
        _MODELS[key] = model
        return model


@register
class BFreeLayer(Layer):
    name = "bfree"
    description = "B-Free DINOv2 classifier (full-res, robust to post-processing). Non-commercial license."
    pack = "bfree-504"
    cost = 8

    def analyze(self, img: ImageInput) -> LayerResult:
        pack = self.packs.get(self.config.get("pack", self.pack)) if self.packs else None
        if pack is None:
            return LayerResult(self.name, "unavailable", notes=[f"pack '{self.pack}' not installed"])
        import numpy as np
        import torch

        model = _load(pack)
        a = np.asarray(img.rgb, dtype=np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0)
        with torch.inference_mode():
            logit = model(x).flatten()[0].item()
        p = 1 / (1 + math.exp(-logit))
        thr = float(self.config.get("threshold", pack.meta.get("threshold", 0.5)))
        ev = {"logit": round(logit, 3), "threshold": thr, "pack": f"{pack.name}@{pack.version}"}
        return LayerResult(self.name, "ai" if p >= thr else "no_signal", score=p, evidence=ev)
