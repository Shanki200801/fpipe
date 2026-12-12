"""Model packs + license metadata + license policy enforcement.

A pack is a directory containing pack.toml (+ weights/preprocess files). The license block in
pack.toml is data; the pipeline's `license_policy` decides whether it is allowed, warned or refused.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:
    import tomllib  # py311+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

POLICIES = ("personal", "commercial", "any")


def packs_dir() -> Path:
    default = Path(__file__).resolve().parent.parent / "packs"
    if getattr(sys, "frozen", False):  # built binary: packs are embedded
        default = Path(sys._MEIPASS) / "packs"  # type: ignore[attr-defined]
    return Path(os.environ.get("FPIPE_PACKS", default))


@dataclass
class License:
    spdx: str = "UNKNOWN"
    commercial_use: object = "unknown"  # True | False | "unknown"
    redistribution: object = "unknown"
    attribution_required: bool = True
    source_url: str = ""
    notes: str = ""


@dataclass
class Pack:
    name: str
    version: str
    path: Path
    kind: str = "classifier"
    license: License = field(default_factory=License)
    meta: dict = field(default_factory=dict)

    def file(self, rel: str) -> Path:
        return self.path / rel


def load_pack(path: Path) -> Pack:
    with open(path / "pack.toml", "rb") as f:
        t = tomllib.load(f)
    lic = License(**t.get("license", {}))
    return Pack(
        name=t["name"],
        version=str(t.get("version", "0")),
        path=path,
        kind=t.get("kind", "classifier"),
        license=lic,
        meta={k: v for k, v in t.items() if k not in ("name", "version", "kind", "license")},
    )


class PackStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = root or packs_dir()

    def list(self) -> List[Pack]:
        out = []
        if self.root.exists():
            for p in sorted(self.root.iterdir()):
                if (p / "pack.toml").exists():
                    out.append(load_pack(p))
        return out

    def get(self, name: str) -> Optional[Pack]:
        p = self.root / name
        return load_pack(p) if (p / "pack.toml").exists() else None


def check_license(pack: Pack, policy: str) -> Dict:
    """Return {'allowed': bool, 'warnings': [...]} for a pack under a policy."""
    if policy not in POLICIES:
        raise ValueError(f"license_policy must be one of {POLICIES}")
    lic = pack.license
    warnings: List[str] = []
    allowed = True
    if lic.commercial_use is not True:
        msg = (
            f"{pack.name}: license '{lic.spdx}' does not permit commercial use"
            if lic.commercial_use is False
            else f"{pack.name}: commercial use of license '{lic.spdx}' is unverified"
        )
        if policy == "commercial":
            allowed = False
            warnings.append("REFUSED (policy=commercial) - " + msg)
        else:
            warnings.append("WARNING - " + msg + " (ok for personal/academic use)")
    if lic.attribution_required:
        warnings.append(f"NOTE - {pack.name}: attribution required ({lic.source_url})")
    return {"pack": pack.name, "version": pack.version, "spdx": lic.spdx, "allowed": allowed, "warnings": warnings}
