"""Export the Community-Forensics pack to ONNX and verify numerical parity + speed vs PyTorch.

Usage: python tools/export_onnx.py packs/commfor-384
"""
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file

pack = Path(sys.argv[1])
size = 384
model = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
sd = {k[4:] if k.startswith("vit.") else k: v for k, v in load_file(str(pack / "model.safetensors")).items()}
model.load_state_dict(sd)
model.eval()

x = torch.randn(1, 3, size, size)
out = pack / "model.onnx"
torch.onnx.export(
    model, x, str(out), input_names=["pixel_values"], output_names=["logit"],
    dynamic_axes={"pixel_values": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17, dynamo=False,
)
print("exported", out, f"{out.stat().st_size/1e6:.1f} MB")

import onnxruntime as ort

sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
xs = torch.randn(4, 3, size, size)
with torch.inference_mode():
    t = time.perf_counter(); ref = model(xs).numpy(); t_torch = (time.perf_counter() - t) / 4
t = time.perf_counter(); got = sess.run(None, {"pixel_values": xs.numpy()})[0]; t_ort = (time.perf_counter() - t) / 4
print("max abs logit diff:", float(np.abs(ref - got).max()))
print(f"torch {t_torch*1000:.0f} ms/img   onnxruntime {t_ort*1000:.0f} ms/img")
assert np.abs(ref - got).max() < 1e-3, "ONNX parity check failed"
print("PARITY OK")
