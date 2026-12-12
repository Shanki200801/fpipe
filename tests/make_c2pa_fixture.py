"""Create a C2PA-signed JPEG that DECLARES AI origin (test cert from c2pa-python fixtures, untrusted root).

Used to test the L1 layer's positive path, since the public benchmark data has C2PA stripped.
Usage: python tests/make_c2pa_fixture.py <in.jpg> <out_ai.jpg> [ai|camera]
"""
import io
import json
import sys
from pathlib import Path

import c2pa

fx = Path(__file__).parent / "fixtures"
src, dst = sys.argv[1], sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else "ai"
dst_type = (
    "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    if kind == "ai"
    else "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
)
manifest = {
    "claim_generator_info": [{"name": "fpipe-test-generator", "version": "0.1"}],
    "title": "test image",
    "assertions": [
        {
            "label": "c2pa.actions",
            "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": dst_type}]},
        }
    ],
}
info = c2pa.C2paSignerInfo(
    alg=c2pa.C2paSigningAlg.ES256,
    sign_cert=(fx / "es256_certs.pem").read_bytes(),
    private_key=(fx / "es256_private.key").read_bytes(),
    ta_url=None,
)
signer = c2pa.Signer.from_info(info)
builder = c2pa.Builder.from_json(json.dumps(manifest))
out = io.BytesIO()
with open(src, "rb") as f:
    builder.sign(signer, "image/jpeg", f, out)
Path(dst).write_bytes(out.getvalue())
print("wrote", dst, len(out.getvalue()), "bytes, kind =", kind)
