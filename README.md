# EAMSC-BS: Edge-Aware Multiscale Curvature and B-Spline Features for Steel Surface Defect Classification

Code, notebooks and results for the manuscript

> K. K. Sen, R. Pranav, P. D. Jerry and N. Beevi S., *"Edge-Aware Multiscale Curvature and B-Spline Features for Optical Steel Surface Defect Classification: Comparison and Fusion with Self-Supervised Learning"*, submitted to *Nondestructive Testing and Evaluation* (Taylor & Francis), 2026. **Under review.**

The project began as **METALYX**, a study of SimCLR self-supervised learning for metal-surface defects. Notebooks from that phase are kept in `notebooks/archive/`.

---

## What the study does

**EAMSC-BS** is a compact 51-dimensional handcrafted representation that concatenates four feature groups:

| Group | Dim. | Computed from |
|---|---:|---|
| B-spline contour descriptor (counts, lengths, areas, curvature, tangent change) | 10 | Cubic smoothing splines fitted to the 20 longest Canny contours |
| Edge and gradient statistics (edge density, components, Sobel magnitude statistics) | 7 | The whole image (defined for every image) |
| Multiscale curvature statistics (8 statistics at smoothing multipliers 0.5, 1, 2) | 24 | The same fitted contours |
| Contour geometry (compactness, circularity, aspect ratio, perimeter measures; mean and max) | 10 | The same contours |

It is compared with, and fused with, a 512-D **SimCLR** ResNet-18 embedding trained from scratch on the training images only. All representations go through the same protocol: a fixed 10-candidate classifier grid (logistic regression, RBF-SVM, random forest, extra trees), selection on validation macro-F1, a single evaluation on a held-out internal-test partition, exact McNemar tests with Holm correction, paired bootstrap intervals and ten resampled splits. LBP, GLCM, HOG and frozen ImageNet ResNet-18 features are reported as reference descriptors. The unchanged pipeline was then evaluated once on a second dataset, X-SDD.

## Data

- **NEU surface-defect database (NEU-DET distribution):** 1,800 grayscale 200 × 200 images in six classes, included in `datasets/NEU-DET/` (see `datasets/README.md`). The byte-identical duplicate `patches_105.jpg` is excluded, leaving 1,799 images. Frozen split (seed 42): **1,151 training / 360 validation / 288 internal test**, manifest SHA-256 `31aa935d6ccb…` (see `splits/README.md`).
- **X-SDD** (Feng et al., *Symmetry* 2021, 13(4):706; IEEE DataPort doi:10.21227/k1wr-rc37): 1,360 images in 7 classes; 1,351 after removing duplicates; stratified 60/20/20 split (seed 42). Not redistributed here.

## Main results

All numbers below are copied from the submitted manuscript. NEU results are on the 288-image internal-test partition; the "10 splits" column is mean ± SD over ten resampled train/test splits of the same image pool.

| Representation | Dim. | NEU test acc. (%) | NEU 10 splits (%) | X-SDD test acc. (%) |
|---|---:|---:|---:|---:|
| B-spline descriptor (contour only) | 10 | 77.78 | 79.17 ± 1.60 | 67.16 |
| HOG | 1,764 | 89.93 | 90.28 ± 1.60 | — |
| **EAMSC-BS** | **51** | **92.71** | **91.39 ± 1.83** | **81.55** |
| SimCLR (ResNet-18, from scratch) | 512 | 92.71 | 93.58 ± 1.10 | 84.13 |
| **EAMSC-BS + SimCLR** | **563** | **97.57** | **96.32 ± 1.08** | **91.51** |
| Edge (7-D) + SimCLR | 519 | 97.92 | — | 91.51 |
| GLCM | 36 | 97.57 | 96.91 ± 0.58 | 91.88 |
| LBP | 54 | 98.26 | 97.57 ± 0.59 | 87.82 |
| LBP + SimCLR | 566 | 98.96 | 98.19 ± 0.89 | 90.04 |
| ImageNet ResNet-18 (frozen, supervised pretraining) | 512 | 99.65 | 99.62 ± 0.30 | 98.15 |

**Findings, as stated in the manuscript:**
- EAMSC-BS matched SimCLR on the NEU internal test (267/288 each; exact McNemar p = 1.000) with 90% fewer dimensions and no learned feature extractor. Across resampled splits and on X-SDD, SimCLR was slightly ahead but not significantly. The two are *comparable*, not equivalent.
- The edge and gradient statistics were the largest single contributor in the ablation. The incremental contribution of the 10-D B-spline descriptor within EAMSC-BS was **not** statistically established.
- EAMSC-BS and SimCLR made different errors, and their fusion improved significantly on SimCLR (NEU: 17 vs 3 discordant images, Holm p = 0.013; better in all ten splits and at every label budget; X-SDD: +7.38 points). **The fusion gain is not specific to B-spline geometry:** the 7 edge statistics alone gave the same gain, and LBP was a stronger fusion partner over the NEU resampled splits.
- Texture descriptors (LBP, GLCM) and frozen ImageNet features were more accurate than EAMSC-BS. The case for EAMSC-BS rests on compactness, explicit geometric meaning and complementarity, not on accuracy.
- The contour-only B-spline descriptor is a zero vector for about 80% of NEU inclusion images, so "no contour found" acts as an accidental class cue. The edge group removes this failure mode.

**Limitations (manuscript §4.6):** the NEU validation and internal-test partitions were used during earlier development, so NEU results are internal benchmark results. X-SDD was evaluated once, with a locked configuration, on a single 271-image test split. The SimCLR reference used one seed and 50 epochs. EAMSC-BS extraction is currently slower on a CPU than SimCLR inference (mean 1,994 ms vs 105 ms per image).

## Repository layout

```text
notebooks/
  paper/      11–15: the notebooks behind every manuscript table (run in order)
  archive/    development history (superseded; not the source of any manuscript number)
src/eamsc_bs/ EAMSC-BS extractor (logic copied unchanged from notebook 11)
scripts/      extract_features.py: command-line feature extraction
splits/       frozen NEU split (manifest awaiting upload) and how to verify its hash
results/      figures extracted from the notebooks; result tables and predictions (awaiting upload)
datasets/     NEU-DET images and annotations
docs/         manuscript-to-notebook traceability
config.py     the manuscript settings in one place (reference only)
```

## Where each manuscript result comes from

| Manuscript | Notebook (`notebooks/paper/`) |
|---|---|
| Table 2, §3.1 (zero B-spline descriptors, CLAHE) | `11_eamsc_bs_feature_extraction` |
| SimCLR checkpoint provenance; B-spline and SimCLR caches | `12_unified_bspline_vs_simclr` |
| Tables 3–5, Figures 3–4 (ablation, paired tests, class-wise results) | `13_unified_statistical_validation` |
| Table 6, Table 7, Figure 5, §3.6, §3.10 training time | `14_fusion_resplits_label_budget_baselines` |
| Table 8 (fusion controls) | `15_fusion_controls_and_xsdd` (Part A) |
| Table 9 (X-SDD) | `15_fusion_controls_and_xsdd` (Part B); executed outputs awaiting upload |
| Table 10 (extraction timing) | timing script awaiting upload |

`docs/manuscript_traceability.md` lists, number by number, what the saved notebook outputs show.

## Reproducing the results

The notebooks were run on Google Colab (Tesla T4 GPU for SimCLR and the ImageNet features; everything else runs on CPU). Each notebook expects a Drive folder `MyDrive/METALYX 2.0/` containing `NEU.zip`, the split manifest and the feature caches written by earlier notebooks. To run elsewhere, change the `PROJECT_ROOT` / path cell at the top of each notebook.

1. `pip install -r requirements.txt`
2. Put the frozen split at `splits/neu_seed42_splits.json` and check its SHA-256 (see `splits/README.md`).
3. Run notebooks 11 → 15 in order. Each notebook asserts the split hash and the filename order of every cache, and notebooks 14 and 15 first reproduce the previous notebook's headline accuracies before doing anything else.

To extract EAMSC-BS features without the notebooks:

```bash
python scripts/extract_features.py datasets/NEU-DET results/features/neu_eamsc_bs.npz
```

**Windows users:** some paths are long. Enable long paths before cloning, or files will be silently skipped:

```bash
git config --global core.longpaths true
```

## Data and materials availability

Per-image prediction files, result tables and run logs for notebooks 11–15 are being added under `results/`; `results/README.md` shows what is present. Cached feature arrays and the SimCLR checkpoint are available from the corresponding author on reasonable request.

## Authors

Kanchi K Sen, R Pranav, Patrick Davis Jerry and Nadera Beevi S (supervisor), Department of Master of Computer Applications, TKM College of Engineering, Kollam, Kerala, India.

## Licence

No licence has been chosen yet; the authors still need to decide. Until a `LICENSE` file is added, all rights are reserved by the authors. The NEU and X-SDD datasets remain under their originators' terms.

## Citation

See `CITATION.cff`. Please cite the manuscript once it is published.
