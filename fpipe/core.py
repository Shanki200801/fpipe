"""Core types: image bundle, layer result, layer base class, registry."""
from __future__ import annotations

import contextlib
import io
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Optional, Type

from PIL import Image

# Verdicts a single layer can emit.
#   ai          - strong evidence the image is AI generated (signed / watermarked / classifier hit)
#   marked      - an invisible watermark was decoded (meaning defined by the embedder)
#   edited      - evidence of manipulation or editing software
#   no_signal   - layer found nothing (NOT proof of authenticity)
#   unavailable - layer could not run (missing pack / dependency)
VERDICTS = ("ai", "marked", "edited", "no_signal", "unavailable")


@dataclass
class ImageInput:
    """Raw bytes are always kept: C2PA, EXIF and JPEG tables need the original file."""

    raw: bytes
    name: str = "<stdin>"
    _pil: Optional[Image.Image] = field(default=None, repr=False)

    @property
    def pil(self) -> Image.Image:
        if self._pil is None:
            im = Image.open(io.BytesIO(self.raw))
            im.load()
            self._pil = im
        return self._pil

    @property
    def rgb(self) -> Image.Image:
        return self.pil.convert("RGB")

    @property
    def mime(self) -> str:
        fmt = (self.pil.format or "").lower()
        return {"jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(fmt, f"image/{fmt}")


@dataclass
class LayerResult:
    layer: str
    verdict: str
    score: Optional[float] = None  # probability-like, 0..1, where applicable
    evidence: Dict[str, Any] = field(default_factory=dict)
    ms: float = 0.0
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ms"] = round(self.ms, 1)
        if self.score is not None:
            d["score"] = round(float(self.score), 5)
        return d


class Layer:
    """Plugin interface. Subclass, set `name`, implement `analyze`."""

    name: str = "layer"
    description: str = ""
    pack: Optional[str] = None  # name of the model pack this layer needs, if any
    cost: int = 0  # relative cost rank used to order layers cheapest-first

    def __init__(self, config: Optional[dict] = None, packs=None):
        self.config = config or {}
        self.packs = packs

    def analyze(self, img: ImageInput) -> LayerResult:  # pragma: no cover - interface
        raise NotImplementedError

    def run(self, img: ImageInput) -> LayerResult:
        t = time.perf_counter()
        try:
            # third-party model code print()s to stdout (e.g. weight downloads); keep stdout pure JSON
            with contextlib.redirect_stdout(sys.stderr):
                res = self.analyze(img)
        except Exception as e:  # a failing layer must never kill the pipeline
            res = LayerResult(self.name, "unavailable", notes=[f"{type(e).__name__}: {e}"])
        res.ms = (time.perf_counter() - t) * 1000
        return res


REGISTRY: Dict[str, Type[Layer]] = {}


def register(cls: Type[Layer]) -> Type[Layer]:
    REGISTRY[cls.name] = cls
    return cls
