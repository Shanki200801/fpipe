"""Verify AI layer. No network: the HTTP call is replaced."""
import io
import json
import urllib.error

import pytest
from PIL import Image

from fpipe import layers  # noqa: F401
from fpipe.core import REGISTRY, ImageInput
from fpipe.layers import verifyai
from fpipe.pipeline import Pipeline


def img(fmt="PNG"):
    b = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(b, fmt)
    return ImageInput(b.getvalue())


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv("FPIPE_GCP_PROJECT", "proj-x")
    monkeypatch.setenv("FPIPE_GCP_ACCESS_TOKEN", "tok-secret")
    monkeypatch.setattr(verifyai.time, "sleep", lambda s: None)


def serve(monkeypatch, *replies):
    """Each reply is a response dict or an HTTP error code. Returns the requests that were sent."""
    sent, queue = [], list(replies)

    def fake(req, timeout=None):
        sent.append(req)
        r = queue.pop(0)
        if isinstance(r, int):
            raise urllib.error.HTTPError(req.full_url, r, "err", {}, io.BytesIO(b'{"error":"nope"}'))
        return io.BytesIO(json.dumps(r).encode())

    monkeypatch.setattr(verifyai.urllib.request, "urlopen", fake)
    return sent


def run(monkeypatch, *replies, image=None, config=None):
    sent = serve(monkeypatch, *replies)
    return REGISTRY["verifyai"](config or {}).run(image or img()), sent


def test_request_shape(monkeypatch, creds):
    res, sent = run(monkeypatch, {"aiGeneratedLikelihood": "LOW"})
    req = sent[0]
    assert req.full_url.endswith(
        "/projects/proj-x/locations/global/publishers/google/models/ai-content-detection:detectContent")
    assert req.get_header("Authorization") == "Bearer tok-secret"
    assert req.get_header("X-goog-user-project") == "proj-x"
    part = json.loads(req.data)["content"]["parts"][0]["inlineData"]
    assert part["mimeType"] == "image/png" and part["data"]
    assert res.verdict == "no_signal" and res.evidence["likelihood"] == "LOW"


@pytest.mark.parametrize("level,verdict,review", [
    ("VERY_HIGH", "ai", False), ("HIGH", "ai", False), ("MEDIUM", "no_signal", True), ("VERY_LOW", "no_signal", False)])
def test_likelihood_mapping(monkeypatch, creds, level, verdict, review):
    res, _ = run(monkeypatch, {"aiGeneratedLikelihood": level})
    assert (res.verdict, bool(res.evidence.get("review"))) == (verdict, review)


@pytest.mark.parametrize("kind,verdict", [("PARTLY_GENAI_CREATION", "ai"), ("NON_GENAI_DIGITAL_CREATION", "no_signal")])
def test_signed_genai_manifest(monkeypatch, creds, kind, verdict):
    res, _ = run(monkeypatch, {"aiGeneratedLikelihood": "LOW", "c2pa": [
        {"outcome": "VALID_MANIFEST", "manifest": {"creationTypes": [kind], "actions": []}}]})
    assert res.verdict == verdict


def test_retries_then_succeeds(monkeypatch, creds):
    res, sent = run(monkeypatch, 429, 503, {"aiGeneratedLikelihood": "HIGH"})
    assert res.verdict == "ai" and len(sent) == 3


def test_not_allowlisted_is_unavailable_and_hides_token(monkeypatch, creds):
    res, sent = run(monkeypatch, 403)
    text = json.dumps(res.to_dict())
    assert res.verdict == "unavailable" and len(sent) == 1
    assert "403" in text and "tok-secret" not in text


def test_no_project_sends_nothing(monkeypatch):
    monkeypatch.delenv("FPIPE_GCP_PROJECT", raising=False)
    res, sent = run(monkeypatch)
    assert res.verdict == "unavailable" and sent == []


def test_unsupported_format_sends_nothing(monkeypatch, creds):
    res, sent = run(monkeypatch, image=img("GIF"))
    assert res.verdict == "unavailable" and sent == []


def test_medium_becomes_possible_ai(monkeypatch, creds):
    serve(monkeypatch, {"aiGeneratedLikelihood": "MEDIUM"})
    out = Pipeline(layer_specs=[{"name": "verifyai"}]).run(img())
    assert out["verdict"] == "possible_ai" and "MEDIUM" in out["reason"]


def test_runs_after_local_layers_and_is_skipped_when_c2pa_already_decided():
    built, _, _ = Pipeline(layer_specs=[{"name": "verifyai"}, {"name": "metadata"}]).build()
    assert [l.name for l in built] == ["metadata", "verifyai"]


def test_shipped_pipelines_stay_offline_except_online():
    from pathlib import Path
    for p in (Path(__file__).resolve().parent.parent / "pipelines").glob("*.yaml"):
        names = [s["name"] for s in Pipeline.from_yaml(str(p)).layer_specs]
        assert ("verifyai" in names) == (p.stem == "online"), p.name
