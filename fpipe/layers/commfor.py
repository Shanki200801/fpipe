"""L4: Community-Forensics ViT-S/16 generated-image classifier (Park & Owens, CVPR 2025).

Code + weights are MIT (verified 2026-12-12). Preprocessing mirrors the authors' test transform:
Resize(shorter side -> 440), CenterCrop(384), ImageNet normalisation. Output = sigmoid(logit) = P(fake).
"""
from __future__ import annotations

import threading

import numpy as np

from ..core import ImageInput, Layer, LayerResult, register

_MODELS: dict = {}
_LOCK = threading.Lock()


def _load(pack, size: int):
    key = (str(pack.path), size)
    with _LOCK:
        if key in _MODELS:
            return _MODELS[key]
        import timm
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(int(__import__("os").environ.get("FPIPE_THREADS", "12")))
        arch = pack.meta.get("arch", f"vit_small_patch16_{size}")
        model = timm.create_model(arch, pretrained=False, num_classes=1)
        sd = load_file(str(pack.file(pack.meta.get("weights", "model.safetensors"))))
        sd = {k[len("vit."):] if k.startswith("vit.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch missing={missing[:3]} unexpected={unexpected[:3]}")
        model.eval()
        _MODELS[key] = model
        return model


def _load_onnx(pack):
    key = ("onnx", str(pack.path))
    with _LOCK:
        if key not in _MODELS:
            import os

            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = int(os.environ.get("FPIPE_THREADS", "12"))
            _MODELS[key] = ort.InferenceSession(str(pack.file("model.onnx")), so, providers=["CPUExecutionProvider"])
        return _MODELS[key]


def preprocess(im, size: int):
    from PIL import Image

    resize = {224: 256, 384: 440}[size]
    w, h = im.size
    s = resize / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    im = im.crop((l, t, l + size, t + size))
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


@register
class CommForLayer(Layer):
    name = "commfor"
    description = "Community-Forensics ViT classifier: P(image is generated). Learned, needs a pack."
    pack = "commfor-384"
    cost = 5

    def analyze(self, img: ImageInput) -> LayerResult:
        pack = self.packs.get(self.config.get("pack", self.pack)) if self.packs else None
        if pack is None:
            return LayerResult(self.name, "unavailable", notes=[f"pack '{self.pack}' not installed"])
        size = int(pack.meta.get("input_size", 384))
        arr = preprocess(img.rgb, size)[None]
        backend = self.config.get("backend", "auto")
        if backend in ("auto", "onnx") and pack.file("model.onnx").exists():
            logit = float(_load_onnx(pack).run(None, {"pixel_values": arr})[0].reshape(-1)[0])
            used = "onnx"
        else:
            import torch

            model = _load(pack, size)
            with torch.inference_mode():
                logit = model(torch.from_numpy(arr))[0, 0].item()
            used = "torch"
        p = 1.0 / (1.0 + float(np.exp(-logit)))
        thr = float(self.config.get("threshold", pack.meta.get("threshold", 0.5)))
        return LayerResult(
            self.name,
            "ai" if p >= thr else "no_signal",
            score=p,
            evidence={"threshold": thr, "pack": f"{pack.name}@{pack.version}", "backend": used},
            notes=["uncalibrated: authors' default threshold"] if "threshold" not in self.config else [],
        )
