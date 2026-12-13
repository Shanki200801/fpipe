"""Optional ONLINE layer: Google's Verify AI API (statistical AI likelihood + C2PA).

This is the only layer that sends the image off the machine. It is in no pipeline except online.yaml.
Needs a Google Cloud project on Google's allowlist:
  export FPIPE_GCP_PROJECT=my-project      (or `project:` in the pipeline YAML)
  gcloud auth login                        (or export FPIPE_GCP_ACCESS_TOKEN=...)
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/ai-content-detection
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

from ..core import ImageInput, Layer, LayerResult, register

URL = ("https://aiplatform.googleapis.com/v1/projects/{p}/locations/global/publishers/google/models/"
       "ai-content-detection:detectContent")
MIMES = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 20 * 1024 * 1024
LEVELS = ("VERY_LOW", "LOW", "MEDIUM", "HIGH", "VERY_HIGH")
RETRY = {429, 503, 504}


def _token() -> str:
    tok = os.environ.get("FPIPE_GCP_ACCESS_TOKEN")
    if tok:
        return tok
    r = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError("no access token: run `gcloud auth login` or set FPIPE_GCP_ACCESS_TOKEN")
    return r.stdout.strip()


def _genai_manifest(manifests) -> bool:
    for m in manifests:
        if m.get("outcome") != "VALID_MANIFEST":
            continue
        d = m.get("manifest") or {}
        if {"FULLY_GENAI_CREATION", "PARTLY_GENAI_CREATION"} & set(d.get("creationTypes") or []):
            return True
        if any("_USING_GENAI_" in a for a in d.get("actions") or []):
            return True
    return False


@register
class VerifyAILayer(Layer):
    name = "verifyai"
    description = "ONLINE: Google Verify AI (uploads the image to Google; allowlist and GCP project needed)."
    cost = 90  # run last: slow, leaves the machine, may be billed

    def analyze(self, img: ImageInput) -> LayerResult:
        project = self.config.get("project") or os.environ.get("FPIPE_GCP_PROJECT")
        if not project:
            return self._unavailable("set FPIPE_GCP_PROJECT (or `project:` in the pipeline)")
        if img.mime not in MIMES:
            return self._unavailable(f"Verify AI accepts JPEG, PNG and WebP, not {img.mime}")
        if len(img.raw) > MAX_BYTES:
            return self._unavailable("image is over the 20 MiB inline limit")

        body = json.dumps({"content": {"parts": [{"inlineData": {
            "mimeType": img.mime, "data": base64.b64encode(img.raw).decode()}}]}}).encode()
        req = urllib.request.Request(URL.format(p=project), data=body, method="POST", headers={
            "Authorization": f"Bearer {_token()}",
            "X-Goog-User-Project": project,
            "Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=float(self.config.get("timeout", 30))) as resp:
                    data = json.load(resp)
                break
            except urllib.error.HTTPError as e:
                if e.code in RETRY and attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                hint = " (is the project on the Verify AI allowlist?)" if e.code == 403 else ""
                return self._unavailable(f"HTTP {e.code}{hint}: {e.read()[:200].decode(errors='replace')}")

        level = data.get("aiGeneratedLikelihood")
        manifests = data.get("c2pa") or []
        if level not in LEVELS:
            return self._unavailable(f"no likelihood in response: {level}")
        ev = {"likelihood": level, "c2pa": [m.get("outcome") for m in manifests],
              "model": data.get("modelVersion")}
        signed = _genai_manifest(manifests)
        flag_at = LEVELS.index(self.config.get("min_level", "HIGH"))
        if signed or LEVELS.index(level) >= flag_at:
            ev["signed_genai"] = signed
            return LayerResult(self.name, "ai", evidence=ev)
        if level == "MEDIUM":
            ev["review"] = f"Verify AI likelihood {level}: check by hand"
        return LayerResult(self.name, "no_signal", evidence=ev)

    def _unavailable(self, why: str) -> LayerResult:
        return LayerResult(self.name, "unavailable", notes=[why])
