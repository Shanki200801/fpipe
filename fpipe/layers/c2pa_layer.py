"""L1: C2PA Content Credentials (signed provenance). Needs the original bytes."""
from __future__ import annotations

import io
import json

from ..core import ImageInput, Layer, LayerResult, register

# IPTC digital source types that mean "made by a generative model"
AI_SOURCE_TYPES = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
)


def _walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


@register
class C2PALayer(Layer):
    name = "c2pa"
    description = "C2PA Content Credentials: signed provenance, detects declared AI origin."
    cost = 1

    def analyze(self, img: ImageInput) -> LayerResult:
        try:
            import c2pa  # type: ignore
        except ImportError:
            return LayerResult(self.name, "unavailable", notes=["c2pa-python not installed"])

        mime = img.mime
        try:
            reader = c2pa.Reader(mime, io.BytesIO(img.raw))
        except Exception as e:
            msg = str(e)
            # no manifest is the normal case for most images
            if "ManifestNotFound" in msg or "No manifest" in msg or "no jumbf" in msg.lower():
                return LayerResult(self.name, "no_signal", evidence={"manifest": False})
            return LayerResult(self.name, "no_signal", evidence={"manifest": False}, notes=[msg[:200]])

        try:
            store = json.loads(reader.json())
        except Exception as e:
            return LayerResult(self.name, "unavailable", notes=[f"manifest parse: {e}"])

        text = json.dumps(store).lower()
        ai_hit = any(t in text for t in AI_SOURCE_TYPES)
        active = store.get("active_manifest")
        manifest = (store.get("manifests") or {}).get(active, {}) if active else {}
        issuer = (manifest.get("signature_info") or {}).get("issuer")
        generator = None
        for k, v in _walk(manifest):
            if k in ("claim_generator", "claim_generator_info") and v:
                generator = v if isinstance(v, str) else json.dumps(v)[:120]
                break
        validation = store.get("validation_status") or []
        ev = {
            "manifest": True,
            "issuer": issuer,
            "claim_generator": generator,
            "ai_source_type": ai_hit,
            "validation_errors": [v.get("code") for v in validation][:5],
        }
        return LayerResult(self.name, "ai" if ai_hit else "no_signal", evidence=ev)
