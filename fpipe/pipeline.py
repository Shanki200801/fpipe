"""Pipeline runner: YAML policy -> ordered layers -> per-layer results + combined verdict + license report."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from . import layers  # noqa: F401  (registers built-ins)
from . import calibrate as calib
from .core import REGISTRY, ImageInput, LayerResult
from .packs import PackStore, check_license

# Layers whose "ai" verdict is declarative evidence, not a statistical guess.
STRONG = {"c2pa", "watermark", "metadata"}


@dataclass
class Pipeline:
    name: str = "default"
    layer_specs: List[dict] = field(default_factory=list)
    license_policy: str = "personal"
    stop_early_on: List[str] = field(default_factory=lambda: ["c2pa"])
    combine: str = "rules"
    calibration: Optional[dict] = None
    review: Optional[dict] = None  # looser thresholds: scores between the two give 'possible_ai'
    store: PackStore = field(default_factory=PackStore)

    @classmethod
    def from_yaml(cls, path: str) -> "Pipeline":
        d = yaml.safe_load(Path(path).read_text())
        specs = []
        for item in d.get("layers", []):
            specs.append({"name": item} if isinstance(item, str) else dict(item))
        return cls(
            name=d.get("pipeline", Path(path).stem),
            layer_specs=specs,
            license_policy=d.get("license_policy", "personal"),
            stop_early_on=d.get("stop_early_on", ["c2pa"]),
            combine=d.get("combine", "rules"),
            calibration=calib.load(str(Path(path).parent / d["calibration"])) if d.get("calibration") else None,
            review=calib.load(str(Path(path).parent / d["review_calibration"])) if d.get("review_calibration") else None,
        )

    def build(self):
        built, licenses, refused = [], [], []
        for spec in self.layer_specs:
            name = spec["name"]
            if name not in REGISTRY:
                raise KeyError(f"unknown layer '{name}'. available: {sorted(REGISTRY)}")
            cls = REGISTRY[name]
            if cls.pack:
                pack = self.store.get(spec.get("pack", cls.pack))
                if pack is not None:
                    lic = check_license(pack, self.license_policy)
                    licenses.append(lic)
                    if not lic["allowed"]:
                        refused.append(name)
                        continue
            cfg = {k: v for k, v in spec.items() if k != "name"}
            if self.calibration and "threshold" not in cfg and name in self.calibration.get("layers", {}):
                cfg["threshold"] = self.calibration["layers"][name]["threshold"]
            built.append(cls(config=cfg, packs=self.store))
        built.sort(key=lambda l: l.cost)
        return built, licenses, refused

    def run(self, img: ImageInput, _built=None) -> dict:
        built, licenses, refused = _built or self.build()
        results: List[LayerResult] = []
        t0 = time.perf_counter()
        for layer in built:
            r = layer.run(img)
            results.append(r)
            if layer.name in self.stop_early_on and r.verdict in ("ai", "marked"):
                break
        if self.calibration and self.combine == "fused":
            fz = calib.apply_fusion(self.calibration, {r.layer: r.score for r in results})
            if fz is not None:
                p, flagged = fz
                results.append(LayerResult("fusion", "ai" if flagged else "no_signal", score=p,
                                           evidence={"features": self.calibration["fusion"]["features"],
                                                     "target_fpr": self.calibration.get("target_fpr")},
                                           notes=["calibrated logistic fusion"]))
        verdict, why = combine(results)
        ask = next((r.evidence["review"] for r in results if r.evidence.get("review")), None)
        if ask and verdict in ("no_ai_signal", "edited"):
            verdict, why = "possible_ai", ask + (" (also: edited)" if verdict == "edited" else "")
        if verdict in ("no_ai_signal", "edited") and self.review:
            for r in results:
                low = self.review.get("layers", {}).get(r.layer, {}).get("threshold")
                if low is not None and r.score is not None and r.score > low:
                    extra = " (also: edited)" if verdict == "edited" else ""
                    verdict = "possible_ai"
                    why = f"{r.layer} score={r.score:.3f} is above the review threshold {low:.3f}: check by hand{extra}"
                    break
        return {
            "pipeline": self.name,
            "file": img.name,
            "verdict": verdict,
            "reason": why,
            "layers": [r.to_dict() for r in results],
            "skipped_by_license_policy": refused,
            "licenses": licenses,
            "total_ms": round((time.perf_counter() - t0) * 1000, 1),
            "calibrated": bool(self.calibration),
            "disclaimer": "no_ai_signal is NOT proof of authenticity; classifier scores are weak evidence unless calibrated on your own domain.",
        }


def combine(results: List[LayerResult]):
    strong = [r for r in results if r.layer in STRONG and r.verdict == "ai"]
    if strong:
        return "declared_ai", f"{strong[0].layer}: declarative AI evidence"
    marked = [r for r in results if r.verdict == "marked"]
    if marked:
        return "watermarked", f"{marked[0].layer}: watermark decoded (payload meaning is provider-defined)"
    fusion = [r for r in results if r.layer == "fusion"]
    # when a calibrated fusion ran, it replaces the individual classifier votes
    stat = [r for r in fusion if r.verdict == "ai"] if fusion else [r for r in results if r.verdict == "ai"]
    if stat:
        best = max(stat, key=lambda r: r.score or 0)
        return "suspicious_ai", f"{best.layer} score={best.score:.3f}" if best.score is not None else best.layer
    edited = [r for r in results if r.verdict == "edited"]
    if edited:
        return "edited", edited[0].layer
    if all(r.verdict == "unavailable" for r in results):
        return "unknown", "no layer could run"
    return "no_ai_signal", "no layer fired"
