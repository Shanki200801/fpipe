import io
import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from fpipe import calibrate as calib
from fpipe import layers  # noqa: F401
from fpipe.core import REGISTRY, ImageInput, Layer, LayerResult, register
from fpipe.packs import License, Pack, PackStore, check_license
from fpipe.pipeline import Pipeline, combine

ROOT = Path(__file__).resolve().parent.parent
FX = Path(__file__).parent / "fixtures"


def png_bytes(text=None, size=(64, 64)):
    im = Image.new("RGB", size, (120, 80, 200))
    b = io.BytesIO()
    meta = None
    if text:
        meta = PngInfo()
        meta.add_text(*text)
    im.save(b, "PNG", pnginfo=meta)
    return b.getvalue()


def jpeg_bytes(software=None):
    im = Image.new("RGB", (64, 64), (10, 200, 10))
    exif = Image.Exif()
    if software:
        exif[0x0131] = software
    b = io.BytesIO()
    im.save(b, "JPEG", exif=exif)
    return b.getvalue()


# ---------- license policy ----------
def _pack(commercial):
    return Pack("p", "1", Path("."), license=License(spdx="X", commercial_use=commercial, source_url="u"))


def test_policy_commercial_refuses_noncommercial_and_unknown():
    assert check_license(_pack(False), "commercial")["allowed"] is False
    assert check_license(_pack("unknown"), "commercial")["allowed"] is False
    assert check_license(_pack(True), "commercial")["allowed"] is True


def test_policy_personal_allows_with_warning():
    r = check_license(_pack(False), "personal")
    assert r["allowed"] is True and any("WARNING" in w for w in r["warnings"])


def test_policy_rejects_bad_value():
    with pytest.raises(ValueError):
        check_license(_pack(True), "nonsense")


def test_bundled_pack_licenses_are_declared():
    store = {p.name: p for p in PackStore().list()}
    assert store["commfor-384"].license.commercial_use is True
    assert store["bfree-504"].license.commercial_use is False
    assert store["trufor"].license.commercial_use is False


# ---------- metadata layer ----------
def test_metadata_detects_ai_markers_in_png_text():
    r = REGISTRY["metadata"]().run(ImageInput(png_bytes(("parameters", "a cat\nNegative prompt: blurry\nSteps: 20"))))
    assert r.verdict == "ai" and "Negative prompt:" in r.evidence["ai_markers"]


def test_metadata_clean_png_is_no_signal():
    assert REGISTRY["metadata"]().run(ImageInput(png_bytes())).verdict == "no_signal"


def test_metadata_flags_editing_software():
    r = REGISTRY["metadata"]().run(ImageInput(jpeg_bytes("Adobe Photoshop 25.0")))
    assert r.verdict == "edited" and "Photoshop" in r.evidence["software"]


# ---------- C2PA ----------
def test_c2pa_no_manifest_is_no_signal():
    r = REGISTRY["c2pa"]().run(ImageInput(jpeg_bytes()))
    assert r.verdict == "no_signal" and r.evidence["manifest"] is False


@pytest.mark.skipif(not (FX / "es256_certs.pem").exists(), reason="c2pa test certs not present")
def test_c2pa_declared_ai_vs_camera(tmp_path):
    src = tmp_path / "in.jpg"
    src.write_bytes(jpeg_bytes())
    out = {}
    for kind in ("ai", "camera"):
        dst = tmp_path / f"{kind}.jpg"
        subprocess.check_call([sys.executable, str(ROOT / "tests" / "make_c2pa_fixture.py"), str(src), str(dst), kind],
                              stdout=subprocess.DEVNULL)
        out[kind] = REGISTRY["c2pa"]().run(ImageInput(dst.read_bytes()))
    assert out["ai"].verdict == "ai" and out["ai"].evidence["ai_source_type"] is True
    assert out["camera"].verdict == "no_signal" and out["camera"].evidence["manifest"] is True
    assert "signingCredential.untrusted" in out["ai"].evidence["validation_errors"]  # test cert is not trusted


# ---------- pipeline ----------
def test_combine_rules_priority():
    mk = lambda l, v, s=None: LayerResult(l, v, score=s)  # noqa: E731
    assert combine([mk("c2pa", "ai"), mk("commfor", "ai", .9)])[0] == "declared_ai"
    assert combine([mk("watermark", "marked"), mk("commfor", "ai", .9)])[0] == "watermarked"
    assert combine([mk("commfor", "ai", .9), mk("trufor", "edited", .8)])[0] == "suspicious_ai"
    assert combine([mk("trufor", "edited", .8)])[0] == "edited"
    assert combine([mk("c2pa", "no_signal")])[0] == "no_ai_signal"
    assert combine([mk("commfor", "unavailable")])[0] == "unknown"


def test_garbage_input_degrades_to_unknown_not_crash():
    p = Pipeline(layer_specs=[{"name": "c2pa"}, {"name": "metadata"}])
    res = p.run(ImageInput(b"definitely not an image", "junk"))
    assert res["verdict"] == "unknown"


def test_early_stop_skips_expensive_layers():
    calls = []

    @register
    class Boom(Layer):
        name, cost = "boom", 99

        def analyze(self, img):
            calls.append(1)
            return LayerResult(self.name, "no_signal")

    p = Pipeline(layer_specs=[{"name": "metadata"}, {"name": "boom"}], stop_early_on=["metadata"])
    res = p.run(ImageInput(png_bytes(("parameters", "x\nNegative prompt: y"))))
    assert res["verdict"] == "declared_ai" and calls == []
    REGISTRY.pop("boom")


def test_license_policy_skips_layer_in_pipeline():
    p = Pipeline(layer_specs=[{"name": "metadata"}, {"name": "bfree"}], license_policy="commercial")
    res = p.run(ImageInput(png_bytes()))
    assert res["skipped_by_license_policy"] == ["bfree"]
    assert all(l["layer"] != "bfree" for l in res["layers"])


def test_unknown_layer_name_is_a_clear_error():
    with pytest.raises(KeyError):
        Pipeline(layer_specs=[{"name": "nope"}]).build()


def test_review_band_gives_possible_ai():
    @register
    class Fixed(Layer):
        name, cost = "fixed", 1

        def analyze(self, img):
            return LayerResult(self.name, "no_signal", score=self.config["s"])

    review = {"layers": {"fixed": {"threshold": 0.2}}}
    try:
        mid = Pipeline(layer_specs=[{"name": "fixed", "s": 0.5}], review=review).run(ImageInput(png_bytes()))
        low = Pipeline(layer_specs=[{"name": "fixed", "s": 0.1}], review=review).run(ImageInput(png_bytes()))
    finally:
        REGISTRY.pop("fixed")
    assert mid["verdict"] == "possible_ai" and low["verdict"] == "no_ai_signal"


def test_shipped_pipelines_load():
    for f in (ROOT / "pipelines").glob("*.yaml"):
        p = Pipeline.from_yaml(str(f))
        assert p.build()[0], f.name


def test_build_refuses_unbundleable_and_unknown_layers():
    from fpipe.build import plan

    for bad in (["trufor"], ["nope"]):
        with pytest.raises(SystemExit):
            plan(bad, "personal", PackStore())


def test_layer_prints_do_not_pollute_stdout(capsys):
    @register
    class Noisy(Layer):
        name, cost = "noisy", 1

        def analyze(self, img):
            print("downloading weights...")
            return LayerResult(self.name, "no_signal")

    try:
        Pipeline(layer_specs=[{"name": "noisy"}]).run(ImageInput(png_bytes()))
    finally:
        REGISTRY.pop("noisy")
    out = capsys.readouterr()
    assert out.out == "" and "downloading" in out.err


# ---------- calibration ----------
def test_apply_fusion_math():
    cal = {"fusion": {"features": ["a", "b"], "weights": [1.0, 0.0], "bias": 0.0, "threshold": 0.7}}
    p, flagged = calib.apply_fusion(cal, {"a": 0.9, "b": 0.1})
    assert abs(p - 0.9) < 1e-3 and flagged is True  # sigmoid(logit(0.9)) == 0.9
    assert calib.apply_fusion(cal, {"a": 0.9, "b": None}) is None


def test_calibration_hits_target_fpr(tmp_path):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 400
    y = np.r_[np.zeros(n), np.ones(n)]
    s1 = np.r_[rng.beta(2, 8, n), rng.beta(6, 4, n)]
    ids = [f"i{i}" for i in range(2 * n)]
    df = pd.DataFrame({"file": ids, "id": ids, "label": np.where(y == 1, "ai", "real"), "variant": "original", "score": s1})
    df.to_csv(tmp_path / "s.csv", index=False)
    cal = calib.fit({"x": str(tmp_path / "s.csv")}, target_fpr=0.05)
    assert 0.02 < cal["cv"]["x"]["achieved_fpr"] < 0.09  # out-of-sample FPR near the 5% target
    assert cal["cv"]["x"]["auroc"] > 0.8


# ---------- model-backed ----------
@pytest.mark.skipif(not (ROOT / "packs/commfor-384/model.onnx").exists(), reason="commfor ONNX pack not built")
def test_commfor_onnx_matches_torch():
    pytest.importorskip("torch")
    im = Image.effect_noise((512, 512), 40).convert("RGB")
    b = io.BytesIO(); im.save(b, "PNG")
    img = ImageInput(b.getvalue())
    store = PackStore()
    a = REGISTRY["commfor"](config={"backend": "onnx"}, packs=store).run(img)
    t = REGISTRY["commfor"](config={"backend": "torch"}, packs=store).run(img)
    assert a.evidence["backend"] == "onnx" and t.evidence["backend"] == "torch"
    assert abs(a.score - t.score) < 1e-4


# ---------- server ----------
def test_http_server_roundtrip(tmp_path):
    from http.server import ThreadingHTTPServer

    from fpipe.server import make_handler

    pipe = Pipeline(layer_specs=[{"name": "metadata"}])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(pipe, pipe.build()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/health"))["ok"] is True
        req = urllib.request.Request(base + "/analyze", data=png_bytes(("parameters", "x\nNegative prompt: y")),
                                     headers={"X-Filename": "t.png"}, method="POST")
        out = json.load(urllib.request.urlopen(req))
        assert out["verdict"] == "declared_ai" and out["file"] == "t.png"
        bad = urllib.request.Request(base + "/analyze", data=b"", method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        srv.shutdown()
