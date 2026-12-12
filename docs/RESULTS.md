# Test results (run 2026-12-13, CPU only: 16 cores, 14 GB RAM, no GPU)

Raw logs: [`docs/logs/`](logs/). Per-image scores: [`runs/`](../runs/). Reproduce: `python bench/get_data.py && bash bench/reproduce.sh`.

## Datasets

| Set | Real | AI | Images | Preparation |
|---|---|---|---|---|
| **WasItAI-768** | 484 CC-licensed photos | 239 from 19 generators released up to 2026 | 723 | center-crop 768 px, no resampling |
| **Defactify-432** | 600 MS-COCO photos | 600: SD 2.1, SDXL, SD3, Midjourney v6 | 1200 | center-crop 432 px, no resampling |

Each also has a JPEG-70 copy. DALL-E 3 images in Defactify are only 270 px, so they are **not** covered.

Cropping matters: in the raw WasItAI split real photos have a median of 12 MP and AI images 1 MP, and scores
correlate with size (r = -0.40). Uncontrolled numbers partly measure resolution.

## 1. Classifier quality (threshold-free)

| Model | Set | AUROC | AUROC after JPEG-70 | detection @1% FPR* | latency |
|---|---|---|---|---|---|
| commfor | WasItAI-768 | 0.802 | 0.730 | 17% | 0.19 s |
| commfor | Defactify-432 | 0.975 | 0.972 | 69% | 0.13 s |
| bfree | WasItAI-768 | 0.560 | - | 4% | 5.9 s |
| bfree | Defactify-432 (120-image subsample) | 0.877 | - | 68% | 6 s |

\* threshold chosen on the same set's real images: the best case, not what you get on new data.

Both models are much better on the Stable Diffusion era than on 2026 generators. Fusing them added nothing
(AUROC 0.899 pooled, same as commfor alone), so `bfree` is not in the default pipeline.

Raw (uncropped) WasItAI, with social-media copies: commfor AUROC 0.766 original, 0.685 WhatsApp, 0.674
Instagram, 0.676 re-shared.

## 2. Thresholds do not transfer (the most important result)

| Threshold fitted on (target FPR) | tested on | real photos flagged | AI detected |
|---|---|---|---|
| Defactify (1%) | WasItAI | **16.5%** | 59% |
| Defactify (5%) | WasItAI | **40.7%** | 85% |
| WasItAI (1%) | Defactify | 0.0% | 26% |
| WasItAI (5%) | Defactify | 0.3% | 59% |

So the shipped thresholds are the conservative WasItAI ones. This choice was made after looking at both sets,
so treat it as tuned on them, not as a blind test.

## 3. What the shipped default does

| | real photos flagged | AI detected |
|---|---|---|
| `suspicious_ai` (strict, 0.93) on WasItAI-768 | 1.4% | 23% |
| `suspicious_ai` (strict, 0.93) on Defactify-432 | 0.0% | 26% |
| `suspicious_ai` or `possible_ai` (>0.14) on WasItAI-768 | 7.0% | 46% |
| `suspicious_ai` or `possible_ai` (>0.14) on Defactify-432 | 0.3% | 59% |

Detection by generator, strict / including `possible_ai`:

- Defactify: SD 2.1 55/86%, SDXL 34/75%, SD3 13/51%, Midjourney v6 **1/21%**
- WasItAI, strong: FLUX.2 80/100%, HiDream 77/100%, Kling 60/100%
- WasItAI, near-blind: FLUX.3 0/9%, Recraft 0/6%, Grok Imagine 0/12% (8-20 images per generator, wide error)

## 4. Other layers

| Layer | Test | Result |
|---|---|---|
| `c2pa` | self-signed test files declaring AI vs camera origin | both handled correctly; test cert reported as untrusted |
| `watermark` | TrustMark embedded into 30 real photos | 30/30 clean, 30/30 JPEG-75, 30/30 half-size; 0/30 false positives |
| `trufor` | 25 real photos, each with a splice, copy-move and blurred patch, saved as PNG and JPEG-90 (`logs/tamper.log`) | PNG: AUROC 0.98 / 0.99 / 0.97, detected 100% / 100% / 96% at 5% FPR. JPEG-90: 0.99 / 0.97 / 0.97, detected 96% / 96% / 92%. About 3 s per 512 px image. Synthetic edits are easier than skilled real forgeries |

The watermark test uses the library's own encoder: it shows the decoder is wired correctly, not that any
provider's images carry this mark. SynthID cannot be checked locally.

## 5. Software tests

- 21 automated tests (`logs/pytest.log`): license policy, each rule-based layer, verdict combination, early
  stop, calibration, ONNX vs PyTorch parity, HTTP server, build refusals.
- Headless-browser test of the upload page, including refusal without the token (`logs/ui_e2e.log`).
- Fresh clone in a new virtualenv following the README (`logs/fresh_install.log`).

## Limitations

Small public sets; one classifier family carries the detection; no real-world forgery benchmark (CASIA etc.);
Linux only for the built binary; thresholds must be re-fitted on your own image source before any real use.
