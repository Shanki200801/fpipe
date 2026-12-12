"""L2: invisible-watermark decoding with Adobe TrustMark (MIT).

A decoded TrustMark payload means *someone* embedded a watermark: providers use it to mark generated or
edited content, but its meaning is defined by whoever embedded it. Verdict is therefore `marked`
(declarative evidence), with the payload in the evidence. Google SynthID cannot be decoded locally
(closed detector) - use Google's SynthID Detector / Verify AI API for that.
"""
from __future__ import annotations

import threading

from ..core import ImageInput, Layer, LayerResult, register

_TM: dict = {}
_LOCK = threading.Lock()


def _get(model_type: str):
    with _LOCK:
        if model_type not in _TM:
            from trustmark import TrustMark  # type: ignore

            _TM[model_type] = TrustMark(verbose=False, model_type=model_type)
        return _TM[model_type]


@register
class WatermarkLayer(Layer):
    name = "watermark"
    description = "TrustMark invisible watermark decoder (cooperating providers). Needs torch + auto-downloaded weights."
    pack = "trustmark"
    cost = 3

    def analyze(self, img: ImageInput) -> LayerResult:
        try:
            tm = _get(self.config.get("model_type", "Q"))
        except ImportError:
            return LayerResult(self.name, "unavailable", notes=["trustmark not installed"])
        secret, present, schema = tm.decode(img.rgb)
        if present:
            return LayerResult(
                self.name, "marked",
                evidence={"scheme": "TrustMark", "payload": secret, "schema": str(schema)},
                notes=["watermark meaning is defined by the embedder; not proof of AI origin by itself"],
            )
        return LayerResult(self.name, "no_signal", evidence={"scheme": "TrustMark", "present": False})
