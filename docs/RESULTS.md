# Benchmark results (CPU, zero-shot, default thresholds)

Data: WasItAI public split (CC-licensed real photos + images from 19 current generators), originals plus
WhatsApp / Instagram / re-shared copies. Machine: 16-core CPU, no GPU. All models used as published, no tuning.
Metrics: AUROC, and detection rate (TPR) at a threshold set so only 1% / 5% of REAL images are flagged.

## 1. Raw split (Community-Forensics, all 747 originals + 3 social copies each)

| variant   | n_ai | n_real | AUROC | TPR@1%FPR | TPR@5%FPR |
|-----------|-----:|-------:|------:|----------:|----------:|
| original  | 261  | 484    | 0.766 | 0.295     | 0.387     |
| whatsapp  | 261  | 482    | 0.685 | 0.130     | 0.314     |
| instagram | 261  | 482    | 0.674 | 0.157     | 0.330     |
| reshared  | 261  | 482    | 0.676 | 0.138     | 0.291     |

Social-media recompression roughly halves detection at a fixed 1% false-positive rate. Latency 190 ms/image.
Per-generator recall at threshold 0.5 ranges from 0% (Grok Imagine) to 100% (HiDream): it behaves like a
detector of specific generator families, not a general one.

## 2. Resolution confound (important)

The split is confounded: real photos have a median of 12 MP (up to 200 MP), AI images a median of 1 MP.
Scores correlate with resolution (Community-Forensics r = -0.40 with log-MP). Raw-split numbers therefore
partly measure image size. B-Free, which does not resize, scored AUROC 0.39 on the raw originals (below chance;
60 AI + 59 real subsample). I verified the B-Free integration reproduces the authors' reference logits exactly
on their demo images (-5.937, -4.442, 4.431, 3.850), so that result is a property of the data, not a wrapper bug.

## 3. Resolution-controlled set (center-crop 768x768, no resampling, lossless)

723 images (239 AI, 484 real); 24 originals smaller than 768 px dropped (22 of them AI, so this set is
biased toward generators that output larger images).

| scorer             | AUROC (95% CI)      | TPR@1%FPR | TPR@5%FPR | latency/img |
|--------------------|---------------------|----------:|----------:|------------:|
| commfor (MIT)      | 0.802 [0.767-0.837] | 0.167     | 0.385     | 0.19 s      |
| bfree (nonprofit)  | 0.560 [0.522-0.609] | 0.042     | 0.142     | 5.9 s       |
| fusion: mean       | 0.697               | 0.130     | 0.331     |             |
| fusion: max        | 0.690               | 0.167     | 0.285     |             |

## Takeaways

1. Best zero-shot learned layer here is Community-Forensics, and it is still weak: ~17% detection at 1% FPR.
2. B-Free (the paper reports strong robustness) did not transfer to these 2026 generators on CPU at the default threshold.
3. Naive fusion of an uninformative scorer with a good one HURTS. Fusion needs calibration/weighting on
   labelled data from the target domain; do not average blindly.
4. Learned layers must be presented as weak evidence. Provenance layers (C2PA, watermark) carry the strong claims.
5. Any benchmark must control for resolution/format; compare layers on identical images.

## Limitations

Small public set (wide CIs); one dataset; thresholds are the authors' defaults (uncalibrated); the crop set
excludes small images; no manipulation (splice/inpaint) benchmark yet (L5 not built); results are CPU-only and
say nothing about accuracy on any private image domain.
