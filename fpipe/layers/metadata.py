"""L3: metadata + cheap classical forensics (no model needed)."""
from __future__ import annotations

import re

from ..core import ImageInput, Layer, LayerResult, register

# byte markers left by generators in XMP / PNG text / EXIF
AI_MARKERS = [
    b"trainedAlgorithmicMedia",
    b"compositeWithTrainedAlgorithmicMedia",
    b"Stable Diffusion",
    b"stable-diffusion",
    b"Midjourney",
    b"DALL-E",
    b"DALL\xc2\xb7E",
    b"Firefly",
    b"Imagen",
    b"SynthID",
    b"Generated with AI",
    b"ComfyUI",
    b"Negative prompt:",
    b"parameters\x00",  # A1111 PNG text chunk key
    b"made with Google AI",
]
EDITOR_RE = re.compile(
    r"(photoshop|lightroom|gimp|affinity|pixelmator|snapseed|facetune|canva|picsart|paint\.net|capture one|luminar)",
    re.I,
)
EXIF_SOFTWARE = 0x0131
EXIF_MAKE, EXIF_MODEL = 0x010F, 0x0110


@register
class MetadataLayer(Layer):
    name = "metadata"
    description = "EXIF/XMP/PNG-text markers, editing software, camera presence, JPEG structure."
    cost = 1

    def analyze(self, img: ImageInput) -> LayerResult:
        raw = img.raw
        ev: dict = {"format": None, "has_exif": False}
        ai_markers = sorted({m.decode("latin1") for m in AI_MARKERS if m in raw})
        if ai_markers:
            ev["ai_markers"] = ai_markers

        pil = img.pil
        ev["format"] = pil.format
        ev["size"] = list(pil.size)

        exif = pil.getexif() if hasattr(pil, "getexif") else {}
        if exif:
            ev["has_exif"] = True
            sw = exif.get(EXIF_SOFTWARE)
            make, model = exif.get(EXIF_MAKE), exif.get(EXIF_MODEL)
            if sw:
                ev["software"] = str(sw)
            if make or model:
                ev["camera"] = f"{make or ''} {model or ''}".strip()
        else:
            ev["camera"] = None

        if pil.format == "JPEG":
            q = getattr(pil, "quantization", None)
            if q:
                ev["jpeg_quant_tables"] = len(q)
                # Estimate quality from the luma table mean (higher mean == lower quality)
                t0 = list(q[0].values()) if isinstance(q[0], dict) else list(q[0])
                ev["jpeg_luma_q_mean"] = round(sum(t0) / len(t0), 2)

        notes = []
        verdict = "no_signal"
        if ai_markers:
            verdict = "ai"
        elif ev.get("software") and EDITOR_RE.search(ev["software"]):
            verdict = "edited"
            notes.append(f"editing software in EXIF: {ev['software']}")
        elif not ev["has_exif"] and pil.format == "JPEG":
            notes.append("JPEG without EXIF: stripped or re-encoded (weak signal)")
        return LayerResult(self.name, verdict, evidence=ev, notes=notes)
