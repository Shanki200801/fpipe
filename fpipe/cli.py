"""fpipe CLI.  cat img.jpg | fpipe analyze -p pipelines/default.yaml"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import REGISTRY, ImageInput
from .packs import PackStore, check_license
from .pipeline import Pipeline


def _cmd_analyze(a):
    pipe = Pipeline.from_yaml(a.pipeline)
    if a.policy:
        pipe.license_policy = a.policy
    built = pipe.build()  # load once, reuse across files
    paths = a.files or ["-"]
    out = []
    for p in paths:
        if p == "-":
            img = ImageInput(sys.stdin.buffer.read(), "<stdin>")
        else:
            img = ImageInput(Path(p).read_bytes(), p)
        out.append(pipe.run(img, _built=built))
    print(json.dumps(out[0] if len(out) == 1 else out, indent=None if a.compact else 2))


def _cmd_layers(a):
    from . import layers  # noqa: F401

    for n, c in sorted(REGISTRY.items()):
        print(f"{n:10s} cost={c.cost} pack={c.pack or '-':14s} {c.description}")


def _cmd_packs(a):
    store = PackStore()
    for p in store.list():
        lic = p.license
        print(f"{p.name}@{p.version}  [{p.kind}]  license={lic.spdx}  commercial={lic.commercial_use}  redistribute={lic.redistribution}")
        print(f"    source: {lic.source_url}")
        if a.policy:
            for w in check_license(p, a.policy)["warnings"]:
                print("    " + w)


def _cmd_notices(a):
    for p in PackStore().list():
        l = p.license
        print(f"- {p.name}@{p.version}: {l.spdx}. Source: {l.source_url}. {l.notes}")


def _cmd_calibrate(a):
    from . import calibrate as calib

    pairs = {}
    for item in a.scores:
        layer, _, path = item.partition("=")
        pairs[layer] = path
    cal = calib.fit(pairs, target_fpr=a.target_fpr)
    calib.save(cal, a.output)
    print(f"calibration written to {a.output}  (n={cal['n']}, ai={cal['n_ai']}, target FPR={a.target_fpr:.0%})")
    print("out-of-sample (group CV):")
    for k, v in cal["cv"].items():
        print(f"  {k:10s} " + "  ".join(f"{m}={x:.3f}" for m, x in v.items()))


def _cmd_install(a):
    from .installer import REGISTRY as R, install

    for n in (list(R) if a.all else a.names):
        install(n)


def _cmd_serve(a):
    from .server import serve

    serve(a.pipeline, a.host, a.port, a.policy)


def _cmd_build(a):
    from .build import build

    build([x.strip() for x in a.layers.split(",") if x.strip()], a.output, a.policy, a.calibration, a.combine,
          a.review_calibration)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fpipe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze", help="analyze image(s); reads stdin if no files")
    s.add_argument("files", nargs="*")
    s.add_argument("-p", "--pipeline", required=True)
    s.add_argument("--policy", choices=["personal", "commercial", "any"])
    s.add_argument("--compact", action="store_true")
    s.set_defaults(f=_cmd_analyze)
    s = sub.add_parser("layers", help="list available layers")
    s.set_defaults(f=_cmd_layers)
    s = sub.add_parser("packs", help="list installed packs + license status")
    s.add_argument("--policy", choices=["personal", "commercial", "any"])
    s.set_defaults(f=_cmd_packs)
    s = sub.add_parser("notices", help="emit attribution NOTICES for installed packs")
    s.set_defaults(f=_cmd_notices)
    s = sub.add_parser("calibrate", help="fit per-layer thresholds + logistic fusion from score CSVs")
    s.add_argument("scores", nargs="+", help="layer=path/to/scores_layer.csv")
    s.add_argument("--target-fpr", type=float, default=0.01)
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(f=_cmd_calibrate)
    s = sub.add_parser("install", help="download model packs from the authors' sources (checksum-verified)")
    s.add_argument("names", nargs="*")
    s.add_argument("--all", action="store_true")
    s.set_defaults(f=_cmd_install)
    s = sub.add_parser("serve", help="HTTP server keeping models loaded: POST /analyze")
    s.add_argument("-p", "--pipeline", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--policy", choices=["personal", "commercial", "any"])
    s.set_defaults(f=_cmd_serve)
    s = sub.add_parser("build", help="bundle chosen layers into one self-contained classifier binary")
    s.add_argument("--layers", required=True, help="comma-separated, e.g. c2pa,metadata,commfor")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--policy", choices=["personal", "commercial", "any"], default="personal")
    s.add_argument("--calibration", help="calibration JSON from `fpipe calibrate`")
    s.add_argument("--combine", choices=["rules", "fused"], default="rules")
    s.add_argument("--review-calibration", help="looser thresholds; scores between the two give 'possible_ai'")
    s.set_defaults(f=_cmd_build)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
