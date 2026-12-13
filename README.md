# fpipe — layered, license-aware image provenance checks

*Is there evidence this image was AI-generated or manipulated?* `fpipe` stacks cheap-to-expensive checks,
each one a plugin ("layer"). You choose the layers, the thresholds and which licenses you are willing to run,
and can compile that choice into **a single binary you pipe images into**.

![upload page](docs/ui.png)

## Read this first

- Verdicts are **evidence, not proof**. `no_ai_signal` does **not** mean an image is real.
- At the default threshold the classifier catches only about **a quarter** of AI images (0–1.4% false
  positives on two public sets), and almost no Midjourney v6. Numbers: [docs/RESULTS.md](docs/RESULTS.md).
- Personal / academic project. Some optional models are **non-commercial**; the tool tracks and enforces that.

## Layers

| Layer | What it checks | Runs on | License | In binary |
|---|---|---|---|---|
| `c2pa` | Signed Content Credentials declaring AI origin | CPU, ms | Apache-2.0 / MIT | yes |
| `metadata` | AI markers in EXIF / XMP / PNG text, editing software | CPU, ms | this repo | yes |
| `watermark` | Adobe TrustMark invisible watermark (**not** SynthID) | torch | MIT | no |
| `commfor` | "Looks generated" classifier (Community Forensics) | ONNX, ~0.2 s | MIT | yes |
| `bfree` | B-Free classifier (weak on our data, off by default) | torch, ~6 s | **non-commercial** | no |
| `trufor` | Splice / local edit detection + heatmap | torch, ~5-13 s | **non-commercial** | no |

## Install (Linux, Python 3.10+)

```bash
git clone <this repo> && cd forensics-pipeline
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[torch,build,dev]'
fpipe install commfor-384                        # classifier weights
python tools/export_onnx.py packs/commfor-384    # torch-free ONNX model
fpipe install trustmark                          # optional: watermark layer
fpipe install trufor bfree-504                   # optional, NON-COMMERCIAL (large downloads)
```

## Use

```bash
fpipe analyze photo.jpg -p pipelines/default.yaml
cat photo.jpg | fpipe analyze -p pipelines/default.yaml --compact
fpipe serve -p pipelines/default.yaml            # http://127.0.0.1:8080  (upload page + POST /analyze)
FPIPE_TOKEN=secret fpipe serve -p pipelines/default.yaml --host 0.0.0.0   # token required off localhost
fpipe layers ; fpipe packs --policy commercial ; fpipe notices
```

### Build your own classifier binary

```bash
fpipe build --layers c2pa,metadata,commfor --policy commercial \
  --calibration calibration/wasitai-fpr1.json \
  --review-calibration calibration/wasitai-fpr5.json -o dist/my-classifier
cat photo.jpg | ./dist/my-classifier          # JSON verdict; no Python or PyTorch needed
./dist/my-classifier --licenses
```

The binary (~143 MB, Linux) embeds the pipeline, thresholds, ONNX model and license notices. It is built for
the OS/architecture you build on.

### Optional online layer: Google Verify AI
`verifyai` is the only layer that sends your image off the machine. It adds Google's AI likelihood score and
C2PA check ([docs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/ai-content-detection)).
The documented response has no separate SynthID result. It is tested here only against mocked responses,
not against the real API.

1. Create a Google Cloud project and submit the
   [allowlist request](https://docs.google.com/forms/d/1FJ_3aUdKSpf0zzi9-fFIEkVMEAqjr17yMcrow1U2K20/viewform).
2. After approval: install the gcloud CLI, run `gcloud auth login`, then `export FPIPE_GCP_PROJECT=your-project`.
3. `fpipe analyze -p pipelines/online.yaml photo.jpg`

Price: not published as of 13 Dec 2026. Set a budget alert on the project before running it in bulk.
`HIGH`/`VERY_HIGH` count as AI (change with `min_level`), `MEDIUM` gives `possible_ai`.

## Verdicts

| Verdict | Meaning |
|---|---|
| `declared_ai` | The file itself says so (signed credential or generator metadata) |
| `watermarked` | A TrustMark payload was decoded (what it means is up to whoever embedded it) |
| `suspicious_ai` | Classifier above the strict threshold |
| `possible_ai` | Between the loose and strict thresholds: check by hand |
| `edited` | Editing software in metadata, or TruFor flags manipulation |
| `no_ai_signal` | Nothing fired (**not** proof it is real) |
| `unknown` | No layer could run (e.g. not an image) |

## Pipelines are policy files

```yaml
pipeline: default
license_policy: personal          # personal | commercial | any
layers: [c2pa, metadata, commfor]
stop_early_on: [c2pa]             # a signed AI declaration skips the rest
calibration: ../calibration/wasitai-fpr1.json
review_calibration: ../calibration/wasitai-fpr5.json
```

Shipped: `default` (fast), `sensitive` (flags more, more false alarms), `full` (adds TruFor heatmaps),
`commercial` (refuses non-commercial packs).

## Calibrate on your own images (do this before trusting it)

Thresholds do **not** transfer between image sources. Make a folder with `metadata.csv`
(`file,id,label(real|ai),variant,media,generator`), then:

```bash
pip install -e '.[bench]'
python bench/run_bench.py --layer commfor --data data/mine --out runs/mine --variants original
fpipe calibrate commfor=runs/mine/scores_commfor.csv --target-fpr 0.01 -o calibration/mine.json
```

## Reproduce the results and tests

```bash
pip install -e '.[bench,dev]'
python bench/get_data.py && bash bench/reproduce.sh   # downloads ~6 GB
bash tests/get_fixtures.sh && pytest
```

Logs from the last run are in `docs/logs/`.

## Adding a layer

Subclass `fpipe.core.Layer`, set `name`/`cost`/`pack`, return a `LayerResult`, decorate with `@register`,
import it in `fpipe/layers/__init__.py`. Model layers need `packs/<name>/pack.toml` with a `[license]` block.

## Licenses and attribution

Third-party code is **not** copied into this repo; `fpipe install` fetches it and the weights from the authors.

- Community Forensics — Park & Owens, CVPR 2025 (MIT)
- TruFor and B-Free — GRIP-UNINA, University of Naples Federico II (informational / nonprofit use only)
- TrustMark — Adobe (MIT) · c2pa-rs / c2pa-python (Apache-2.0 / MIT)
- Evaluation data: WasItAI public benchmark; Defactify image dataset (no license stated on its card)

No license has been chosen yet for this repository's own code.
