# MetalDefectSSL — Self-Supervised Learning and Handcrafted Features for Steel Surface Defect Classification

Code, experimental notebooks, statistical analyses and supporting results for the research manuscript:

> Kanchi K Sen, R Pranav, Patrick Davis Jerry and Nadera Beevi S.
>
> **"When does self-supervised pretraining pay off? A controlled comparison with handcrafted features for steel surface defect classification."**

Manuscript prepared for submission to the **Journal of Intelligent Manufacturing**, Springer Nature.

---

## Overview

Automated steel surface inspection requires reliable image representations for identifying manufacturing defects. Although self-supervised learning can extract representations from unlabelled images, its advantages over compact handcrafted descriptors and readily available pretrained networks require careful evaluation.

This study investigates when SimCLR-based self-supervised pretraining provides meaningful benefits over handcrafted features and whether the benefits of feature fusion persist as the learned representation becomes stronger.

The study compares:

- Cubic B-spline geometric features
- Sobel gradient statistics
- Local Binary Pattern (LBP) features
- Haar wavelet features
- SimCLR representations trained from scratch
- Frozen ImageNet-pretrained ResNet-18 representations
- Handcrafted and self-supervised feature fusion

The objective is not to introduce a new state-of-the-art neural architecture, but to provide a controlled empirical comparison that supports informed model selection for industrial surface inspection.

---

## Research Background

This project originated as **METALYX**, an academic research project investigating self-supervised learning for metal surface defect classification.

The initial research question was:

> Can geometric features extracted using cubic B-splines complement SimCLR representations and improve steel surface defect classification?

Initial experiments showed that adding B-spline features improved a SimCLR model trained for 50 epochs.

This motivated further investigations into:

1. Whether the improvement was specific to B-spline geometry.
2. Whether simpler handcrafted descriptors could provide similar benefits.
3. Whether the improvement persisted with stronger SimCLR configurations.
4. How different pretraining budgets affected feature-fusion performance.
5. Whether the findings generalised to a more challenging dataset.
6. Whether domain-specific self-supervised pretraining offered advantages over frozen ImageNet features.

Earlier work also investigated a 51-dimensional representation named **EAMSC-BS (Edge-Aware Multiscale Curvature and B-Spline Features)**.

EAMSC-BS remains part of the project's experimental history. It is not presented as the principal contribution of the current manuscript.

---

## Research Contributions

The main contributions of this study are:

- A controlled comparison of handcrafted, self-supervised and ImageNet-pretrained representations using a common downstream classifier-selection protocol.

- An investigation of how handcrafted feature-fusion benefits change with the strength of the self-supervised representation.

- An evaluation of five SimCLR pretraining budgets: 25, 50, 100, 200 and 300 epochs, with repeated training seeds and budget-specific learning-rate schedules.

- A strip-disjoint evaluation on GC10-DET, reducing the risk of closely related images appearing across training, validation and test partitions.

- Statistical evaluation using paired bootstrap confidence intervals, exact McNemar tests, Holm correction and Bonferroni-adjusted intervals where applicable.

- An investigation of computational costs, probability calibration and practical representation selection for steel surface inspection.

---

## Feature Representations

| Representation | Dimensions | Description |
|---|---:|---|
| B-spline | 10 | Contour counts, lengths, areas, curvature and tangent-direction statistics |
| Gradient | 3 | Mean, standard deviation and 90th percentile of Sobel gradient magnitude |
| LBP | 54 | Multiscale uniform Local Binary Pattern histograms |
| Haar wavelet | 18 | Statistical summaries of three-level Haar wavelet detail sub-bands |
| All handcrafted features | 85 | Concatenation of the four handcrafted descriptors |
| SimCLR ResNet-18 | 512 | Self-supervised representation learned from training images |
| Frozen ImageNet ResNet-18 | 512 | Representation extracted from a supervised pretrained network |

The handcrafted representations are also individually concatenated with SimCLR embeddings to investigate feature complementarity.

### Feature Fusion

| Fusion representation | Dimensions |
|---|---:|
| SimCLR + B-spline | 522 |
| SimCLR + Gradient | 515 |
| SimCLR + LBP | 566 |
| SimCLR + Haar wavelet | 530 |

Feature concatenation is used as an established fusion method rather than a newly proposed architecture.

---

## Methodology

### B-Spline Feature Extraction

The geometric descriptor is extracted using:

1. Grayscale image preprocessing.
2. Gaussian smoothing.
3. Canny edge detection with thresholds of 40 and 120.
4. Contour extraction.
5. Selection of the 20 longest contours for spline fitting.
6. Cubic parametric smoothing spline fitting.
7. Curvature and tangent-direction analysis.
8. Aggregation into a 10-dimensional geometric feature vector.

The spline smoothing parameter is:

```text
s = max(1, 0.05 × n)
```

where `n` is the number of contour points after removing repeated neighbouring points.

Each fitted spline is evaluated at 100 equally spaced parameter values.

When no valid contour can be fitted, the descriptor is represented by a zero vector.

This limitation is particularly relevant for low-contrast defects, where reliable contours may not be available.

### SimCLR Self-Supervised Learning

SimCLR uses:

- ResNet-18 encoder without ImageNet initialisation.
- A two-layer projection head.
- A 128-dimensional contrastive projection.
- Two augmented views of each training image.
- Normalized Temperature-scaled Cross-Entropy (NT-Xent) loss.
- Cosine similarity between projected representations.

After pretraining, the projection head is discarded and the 512-dimensional encoder output is used for downstream classification.

### SimCLR Configurations

| Parameter | Initial configuration | Stronger configuration |
|---|---|---|
| Encoder | ResNet-18 | ResNet-18 |
| Pretraining epochs | 50 | 300 |
| Batch size | 32 | 256 |
| Temperature | 0.5 | 0.2 |
| Optimiser | Adam | AdamW |
| Learning rate | 0.001 | Peak 0.001 |
| Learning-rate schedule | Constant | Linear warm-up and cosine decay |
| Random crop area | 0.8–1.0 | 0.2–1.0 |
| Flips | Horizontal | Horizontal and vertical |
| Input normalisation | None | Training-set statistics |
| Training seeds | 1 | 3 |

The initial and stronger configurations differ in multiple settings. Their comparison does not independently identify the effect of any individual hyperparameter.

### Training-Budget Evaluation

The stronger configuration is evaluated at:

```text
25, 50, 100, 200 and 300 epochs
```

Each budget is trained separately with its own complete warm-up and cosine learning-rate schedule.

Consequently, this experiment compares complete pretraining budgets rather than isolating the causal effect of epoch count alone.

### Downstream Classification

All representations are evaluated using the same ten-candidate classifier grid:

| Classifier | Hyperparameters |
|---|---|
| Logistic Regression | C = 0.1, 1, 10 |
| RBF Support Vector Machine | C = 0.1, 1, 10 |
| Random Forest | 300, 500 trees |
| Extra Trees | 300, 500 trees |

The classifier with the highest validation macro-F1 is selected for test evaluation.

For the main log-loss fusion analysis, a fixed class-balanced logistic regression classifier with `C = 1` is used across representations.

Feature standardisation is fitted using training-partition statistics.

---

## Datasets

### NEU-DET

The NEU steel surface defect dataset contains 1,800 grayscale images of size 200 × 200 pixels across six defect categories:

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

One byte-identical duplicate is excluded, leaving 1,799 unique images.

The frozen data partition is:

| Partition | Images |
|---|---:|
| Training | 1,151 |
| Validation | 360 |
| Internal test | 288 |
| Total | 1,799 |

Split seed: `42`

Split manifest SHA-256 prefix: `31aa935d6ccb`

The NEU-DET test partition was used during earlier project development. Results on this partition are therefore interpreted as internal benchmark results rather than independent confirmation.

Dataset source:

https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm

### GC10-DET

GC10-DET is a more challenging steel surface defect dataset containing ten defect classes.

The study uses a public annotated dataset distribution from Hugging Face:

https://huggingface.co/datasets/lzhzj/gc10-det

Dataset revision:

```text
f02fd37e11b3989e313638e2a8bb49571688b34b
```

The selected distribution contains 2,292 annotated source images.

Following annotation-based defect cropping, filtering and duplicate-crop removal, the classification dataset contains:

- 3,316 defect crops.
- 465 filename-derived steel-strip groups.
- 10 defect classes.
- 5 strip-disjoint folds.

Existing bounding-box and class annotations are used during crop preparation. Class labels are not supplied to SimCLR during representation pretraining.

The fold distribution is:

| Fold | Defect crops |
|---|---:|
| Fold 0 | 680 |
| Fold 1 | 581 |
| Fold 2 | 655 |
| Fold 3 | 649 |
| Fold 4 | 751 |
| Total | 3,316 |

Each fold serves once as the test partition, with the next fold serving as validation data and the remaining three folds used for training.

The final SimCLR evaluation includes:

```text
5 pretraining budgets × 5 folds × 3 seeds = 75 model runs
```

Images and crops belonging to the same recorded strip group are assigned to the same fold.

Original dataset reference:

Lv et al. (2020). Deep metallic surface defect detection: The new benchmark and detection network. Sensors, 20(6), 1562.

https://doi.org/10.3390/s20061562

### X-SDD

X-SDD contains hot-rolled steel strip defects across seven classes.

The earlier exploratory evaluation uses:

- 1,351 unique images after duplicate removal.
- A stratified data partition.
- 271 test images.

Only the earlier SimCLR configuration and selected handcrafted and pretrained baselines were evaluated on X-SDD.

These results are exploratory and do not establish the effect of stronger self-supervised pretraining.

Dataset reference:

Feng et al. (2021). X-SDD: A new benchmark for hot rolled steel strip surface defects detection. Symmetry, 13(4), 706.

https://doi.org/10.3390/sym13040706

---

## Main Results

### NEU-DET: Single Representations

Results on the frozen 288-image internal-test partition.

| Representation | Dimensions | Correct predictions | Accuracy (%) |
|---|---:|---:|---:|
| B-spline | 10 | 224/288 | 77.78 |
| Gradient | 3 | 241/288 | 83.68 |
| LBP | 54 | 283/288 | 98.26 |
| Haar wavelet | 18 | 284/288 | 98.61 |
| Initial SimCLR | 512 | 267/288 | 92.71 |
| Stronger SimCLR — Seed 0 | 512 | 287/288 | 99.65 |
| Stronger SimCLR — Seed 1 | 512 | 287/288 | 99.65 |
| Stronger SimCLR — Seed 2 | 512 | 287/288 | 99.65 |
| Frozen ImageNet ResNet-18 | 512 | 287/288 | 99.65 |

The 18-dimensional Haar wavelet descriptor achieves 98.61% accuracy without representation pretraining.

The stronger SimCLR configuration improves on the initial configuration by 20 correctly classified test images. However, its three-image improvement over the Haar wavelet descriptor is not statistically significant under the reported paired comparison.

Frozen ImageNet features achieve the same test accuracy as the stronger SimCLR configuration.

---

### NEU-DET: Effect of Feature Fusion

The effect of fusion is measured as:

```text
Change in log-loss = Fused representation log-loss
                     − SimCLR-only log-loss
```

Negative values indicate an improvement.

| Added descriptor | Initial SimCLR: change in log-loss | Stronger SimCLR: mean change in log-loss |
|---|---:|---:|
| B-spline | −0.058 | −0.0003 |
| Gradient | −0.084 | −0.0001 |
| Haar wavelet | −0.098 | −0.0006 |
| LBP | −0.114 | −0.0003 |

The initial SimCLR model has a log-loss of approximately 0.161.

Adding B-spline features reduces this to approximately 0.103, corresponding to a reduction of approximately 36%.

For the stronger configuration, the mean improvement from B-spline fusion is practically negligible.

All four handcrafted descriptors improve the initial model's log-loss, but their improvements are substantially smaller with the stronger configuration.

These findings indicate that the usefulness of feature fusion depends on the quality of the underlying learned representation.

They do not establish that the handcrafted information is necessarily redundant within the learned representation.

---

### NEU-DET: Pretraining Budgets

| Epochs | Mean SimCLR log-loss | Correct predictions across 3 seeds |
|---:|---:|---|
| 25 | 0.0716 | 281, 283, 281 |
| 50 | 0.0759 | 282, 283, 282 |
| 100 | 0.0593 | 285, 284, 283 |
| 200 | 0.0113 | 287, 288, 286 |
| 300 | 0.0057 | 288, 288, 287 |

The stronger configuration trained for only 25 epochs already performs substantially better in log-loss than the initial 50-epoch configuration.

This indicates that the initial model's limitations cannot be attributed solely to its number of training epochs.

For B-spline fusion, the predefined criterion for a decreasing benefit with increasing pretraining budget is not satisfied on NEU-DET.

---

### GC10-DET: Final Five-Fold Evaluation

Results are based on 3,316 defect crops from 465 recorded strip groups, using five test folds and three training seeds per fold for SimCLR.

| Representation | Macro-F1 | 95% confidence interval | Accuracy (%) |
|---|---:|---|---:|
| B-spline | 0.379 | [0.345, 0.411] | 36.8 |
| Gradient | 0.280 | [0.250, 0.310] | 32.8 |
| LBP | 0.501 | [0.450, 0.545] | 53.5 |
| Haar wavelet | 0.557 | [0.512, 0.593] | 62.7 |
| All handcrafted features | 0.644 | [0.591, 0.683] | 69.5 |
| Frozen ImageNet ResNet-18 | 0.776 | [0.741, 0.802] | 83.2 |
| SimCLR — 25 epochs | 0.656 | [0.618, 0.688] | 72.7 |
| SimCLR — 50 epochs | 0.712 | [0.674, 0.742] | 77.8 |
| SimCLR — 100 epochs | 0.747 | [0.710, 0.774] | 80.8 |
| SimCLR — 200 epochs | 0.763 | [0.725, 0.793] | 82.1 |
| SimCLR — 300 epochs | 0.767 | [0.731, 0.795] | 82.5 |

Confidence intervals are calculated using bootstrap resampling of whole strip groups.

SimCLR exceeds the Haar wavelet baseline at every tested pretraining budget.

The smallest tested budget satisfying the predefined comparison criterion is 25 epochs.

However, SimCLR does not exceed the mean performance of frozen ImageNet features at any tested budget.

The differences between SimCLR and ImageNet at 200 and 300 epochs are not statistically clear. This does not establish equivalence.

---

### GC10-DET: B-Spline Feature Fusion

| Pretraining epochs | Change in log-loss | 95% confidence interval |
|---:|---:|---|
| 25 | +0.007 | [−0.021, 0.035] |
| 200 | +0.040 | [0.007, 0.073] |
| 300 | +0.034 | [0.008, 0.061] |

Positive changes indicate worse log-loss.

B-spline fusion provides no clear benefit at the shortest tested budget and increases log-loss at the 200- and 300-epoch budgets.

The estimated slope is:

```text
+0.009 log-loss per doubling of the pretraining budget
95% confidence interval: [0.003, 0.014]
```

The positive slope satisfies the predefined trend criterion.

However, this should not be interpreted as the disappearance of a statistically established initial benefit, because no such benefit was demonstrated at 25 epochs.

B-spline fusion does not clearly change macro-F1 at any tested GC10-DET budget.

### GC10-DET: Haar Wavelet Fusion

Haar wavelet features reduce SimCLR log-loss at 25 epochs:

```text
Change in log-loss: −0.153
95% confidence interval: [−0.230, −0.075]
```

At 300 epochs, the estimated change is:

```text
Change in log-loss: −0.013
95% confidence interval: [−0.037, 0.013]
```

This provides evidence that the benefit of wavelet fusion diminishes with increasing pretraining budgets.

Not all descriptors follow this pattern. LBP retains a small estimated log-loss benefit at 300 epochs.

---

### Earlier Exploratory Results on X-SDD

| Representation | Test accuracy (%) |
|---|---:|
| B-spline | 67.16 |
| Initial SimCLR | 84.13 |
| LBP | 87.82 |
| Frozen ImageNet ResNet-18 | 98.15 |

These results are based on a single exploratory test partition.

The stronger SimCLR configuration and Haar wavelet descriptor were not evaluated on X-SDD.

---

## Calibration Analysis

The final GC10-DET evaluation additionally investigates probability calibration.

| Representation | Brier score | Expected calibration error |
|---|---:|---:|
| SimCLR — 25 epochs | 0.402 | 0.117 |
| SimCLR — 300 epochs | 0.283 | 0.098 |
| Frozen ImageNet ResNet-18 | 0.279 | 0.091 |

Lower values are preferable for both metrics.

Longer SimCLR pretraining improves the Brier score, although the expected calibration error changes relatively little beyond 50 epochs.

No post-hoc probability recalibration was performed.

---

## Computational Cost

SimCLR experiments were conducted using an NVIDIA Tesla T4 GPU in Google Colab.

### NEU-DET Pretraining Time

| Configuration | Epochs | Augmentation device | Approximate time |
|---|---:|---|---:|
| Initial | 50 | CPU | 56 min (estimated) |
| Stronger | 300 | CPU | 4 hours |
| Stronger | 25 | GPU | 1.1 min |
| Stronger | 50 | GPU | 2.3 min |
| Stronger | 100 | GPU | 4.6 min |
| Stronger | 200 | GPU | 9.2 min |
| Stronger | 300 | GPU | 13.8 min |

Moving image augmentation from the CPU to the GPU substantially reduces pretraining time.

### GC10-DET Pretraining Time

| Epochs | Approximate time per run |
|---:|---:|
| 25 | 2 min |
| 100 | 8 min |
| 300 | 25 min |

### Handcrafted Feature Extraction on NEU-DET

| Descriptor | Approximate extraction time per image |
|---|---|
| Haar wavelet | 2 ms |
| Gradient | 2 ms |
| LBP | 85 ms |
| B-spline | 80 ms median; 626 ms mean |

These measurements are indicative and were obtained under different execution conditions.

The reported timings do not constitute a complete end-to-end comparison of training, inference or industrial deployment costs.

---

## Principal Findings

1. **Simple handcrafted descriptors remain competitive.**

   On NEU-DET, Haar wavelet features achieve 98.6% accuracy using only 18 dimensions and without representation pretraining.

2. **The strength of the baseline matters.**

   Handcrafted feature fusion provides substantial benefits to the initial SimCLR configuration but almost no benefit to the stronger configuration on NEU-DET.

3. **B-spline fusion is not consistently beneficial.**

   B-spline features improve the initial SimCLR model, but the improvement becomes negligible with stronger training on NEU-DET. On GC10-DET, they worsen log-loss at longer pretraining budgets.

4. **Dataset difficulty influences representation selection.**

   SimCLR substantially exceeds the handcrafted baselines on GC10-DET at sufficient pretraining budgets, whereas NEU-DET is close to saturation for several representations.

5. **Frozen ImageNet features are an important baseline.**

   Domain-specific SimCLR pretraining does not outperform the mean performance of frozen ImageNet features at any tested GC10-DET budget.

6. **Fusion improvement does not automatically establish complementarity.**

   An improvement over a weak learned representation is insufficient evidence that handcrafted features contain information unavailable to a stronger representation.

7. **Evaluation design matters.**

   Strip-disjoint data partitions, repeated training seeds and statistical uncertainty estimates provide a more informative assessment than a single randomly partitioned benchmark.

---

## Practical Recommendations

For steel surface inspection and related industrial classification tasks:

1. Establish simple handcrafted baselines using Haar wavelet or LBP descriptors.

2. Evaluate frozen ImageNet-pretrained representations before investing in domain-specific self-supervised pretraining.

3. Consider self-supervised learning when simpler representations leave meaningful classification errors or when substantial unlabelled training data are available.

4. Evaluate multiple pretraining settings before concluding that handcrafted feature fusion improves a learned representation.

5. Split manufacturing images by recorded strip or coil groups rather than randomly separating closely related frames.

6. Report class-wise performance, uncertainty estimates and calibration when classification outputs support industrial decisions.

These recommendations are based on the evaluated datasets and configurations, rather than a universal claim about all self-supervised methods.

---

## Experimental History

| Experiment | Description |
|---|---|
| 11 | EAMSC-BS feature extraction and geometric analysis |
| 12 | Unified B-spline and SimCLR representation comparison |
| 13 | Statistical validation and feature ablation |
| 14 | Fusion, repeated splits, limited-label experiments, baseline comparisons and timing |
| 15 | Fusion controls and earlier exploratory X-SDD evaluation |
| 16 | Stronger SimCLR configuration with three training seeds |
| 17 | NEU-DET pretraining-budget evaluation |
| 18 | Initial strip-disjoint GC10-DET evaluation |
| 19 | Extended GC10-DET evaluation with three seeds per fold |
| 20 | Final five-fold GC10-DET evaluation with three seeds, calibration and sensitivity analyses |

Experiments 11–15 document the earlier development of the project.

Experiments 16–20 support the transition towards the current controlled comparison of handcrafted and self-supervised representations.

Experiment 20 provides the final aggregated GC10-DET results reported in the manuscript.

The earlier limited-label experiments use the initial SimCLR and EAMSC-BS configurations. They should not be interpreted as a comprehensive label-efficiency comparison of the final representations.

---

## Repository Organisation

The project materials are organised around the following structure. Some results and supplementary files may require upload or synchronisation before the repository is complete.

```text
MetalDefectSSL/
│
├── notebooks/
│   ├── paper/
│   │   └── Research experiment notebooks
│   └── archive/
│       └── Earlier METALYX development notebooks
│
├── src/
│   └── eamsc_bs/
│       └── Earlier handcrafted feature extraction implementation
│
├── scripts/
│   └── Feature extraction and supporting analysis scripts
│
├── datasets/
│   ├── NEU-DET/
│   └── README.md
│
├── splits/
│   └── Dataset split definitions and verification instructions
│
├── results/
│   └── Experimental reports, predictions, figures and run logs
│
├── docs/
│   └── Manuscript-to-experiment traceability documentation
│
├── config.py
├── requirements.txt
├── CITATION.cff
└── README.md
```

Earlier development notebooks are retained for transparency and research provenance.

The latest manuscript supersedes earlier manuscript-specific interpretations of EAMSC-BS and feature fusion.

---

## Experimental Result Archives

The supporting experiment archives include:

```text
Experiment_14_results.zip
Experiment_15_results.zip
Experiment_16_results.zip
Experiment_17_results.zip
Experiment_18_results.zip
Experiment_19_results.zip
Experiment_20_results.zip
```

Depending on the experiment, these archives contain:

- Classification result tables.
- Per-image or per-crop predictions.
- Stored class probabilities.
- Statistical comparisons.
- Pretraining loss histories.
- Bootstrap confidence intervals.
- Dataset and fold manifests.
- Locked experimental configurations.
- Computational cost reports.
- Calibration results.
- Run logs.
- Supporting figures.

### Key Result Files

| Experiment | File | Purpose |
|---|---|---|
| 16 | `reports/results_all_arms.csv` | Stronger SimCLR representation comparisons |
| 16 | `reports/summary_across_seeds.csv` | Summary across training seeds |
| 17 | `reports/accuracy_by_arm.csv` | NEU-DET accuracy by representation and budget |
| 17 | `reports/logloss_curve.csv` | NEU-DET feature-fusion effects |
| 17 | `reports/logloss_trend.csv` | Fusion trend analysis |
| 17 | `reports/pretraining_cost.csv` | NEU-DET pretraining time |
| 18 | `reports/crops_and_folds.csv` | GC10-DET crop and fold manifest |
| 19 | `reports/macro_f1.csv` | Intermediate three-fold, three-seed results |
| 19 | `reports/logloss_slope.csv` | Intermediate fusion trend analysis |
| 20 | `SUMMARY.txt` | Final GC10-DET experiment summary |
| 20 | `reports/macro_f1.csv` | Final five-fold classification results |
| 20 | `reports/claims.csv` | Statistical comparisons and sensitivity analyses |
| 20 | `reports/calibration.csv` | Calibration analysis |
| 20 | `reports/recall_by_class.csv` | Class-wise recall |
| 20 | `reports/predictions.csv` | Final prediction records |
| 20 | `reports/pretraining_cost.csv` | GC10-DET pretraining time |
| 20 | `logs/folds.json` | Recorded fold definitions |
| 20 | `logs/locked_configuration.json` | Experimental configuration |

File paths in this table are relative to the contents of the respective experiment archives.

The final GC10-DET conclusions should be reproduced from Experiment 20 rather than the intermediate results of Experiments 18 and 19.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/r-pranav-git/MetalDefectSSL.git
cd MetalDefectSSL
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The experiments primarily use:

- Python
- PyTorch
- torchvision
- NumPy
- SciPy
- pandas
- OpenCV
- scikit-learn
- scikit-image
- PyWavelets
- Matplotlib
- Jupyter Notebook
- Google Colab

GPU acceleration is recommended for SimCLR pretraining.

### Windows Users

Some dataset and experiment paths may exceed the default Windows path-length limit.

Git long-path support can be enabled before cloning:

```bash
git config --global core.longpaths true
```

---

## Reproducing the Experiments

The experiments were primarily executed using Google Colab.

Earlier notebooks expect a Google Drive project directory:

```text
MyDrive/METALYX 2.0/
```

To reproduce the experiments in another environment:

1. Install the required dependencies.
2. Obtain the datasets from their respective sources.
3. Restore the frozen NEU-DET partition and verify its manifest hash.
4. Use the recorded GC10-DET crop definitions and strip-disjoint fold assignments.
5. Configure the dataset, cache and output paths in the relevant notebooks.
6. Restore any required feature caches and intermediate experiment outputs.
7. Execute the relevant notebooks using their recorded configurations.
8. Compare the generated outputs against the saved experimental reports.

### Recommended Experiment Order

```text
Earlier project development:
11 → 12 → 13 → 14 → 15

Stronger representation and budget evaluation:
16 → 17

GC10-DET evaluation and extensions:
18 → 19 → 20
```

The later GC10-DET experiments build upon saved configurations and outputs from earlier stages.

Independent reproduction may require intermediate checkpoints, feature caches and supplementary analysis scripts in addition to the notebooks.

The available materials and their upload status should be checked before beginning a complete reproduction.

---

## Statistical Evaluation

The study uses the following evaluation methods:

- Accuracy.
- Macro-averaged F1 score.
- Class-wise recall.
- Multiclass log-loss.
- Wilson 95% confidence intervals.
- Exact McNemar tests.
- Holm multiple-comparison correction.
- Paired bootstrap confidence intervals.
- Bonferroni-adjusted confidence intervals.
- Strip-level bootstrap resampling.
- Seed-resampling sensitivity analysis.
- Multiclass Brier score.
- Expected calibration error.

The main GC10-DET confidence intervals are conditional on the recorded data partitions and trained encoders.

The overlapping training partitions in the five-fold evaluation mean that the folds are not independent experimental replications.

---

## Limitations

The main limitations of the study include:

- NEU-DET is a small and nearly saturated benchmark.
- The NEU-DET test partition was used during earlier project development.
- Some descriptor choices and supplementary analyses were informed by earlier results.
- The initial and stronger SimCLR configurations differ in multiple hyperparameters.
- The training-budget comparison includes budget-specific learning-rate schedules.
- GC10-DET fold extensions were performed after earlier results were available.
- The five GC10-DET training partitions overlap.
- GC10-DET strip groups are derived from recorded filename information.
- GC10-DET crop preparation requires existing defect annotations.
- The final controlled comparison does not comprehensively evaluate reduced label availability.
- Only SimCLR with a ResNet-18 encoder is evaluated as the self-supervised learning method.
- The study addresses classification of defect images and annotated crops, not end-to-end defect localisation.
- Complete pipeline and industrial deployment costs were not measured.
- The observed reductions in fusion benefit do not directly establish representational redundancy.

These limitations should be considered when interpreting the findings and applying them to other industrial datasets.

---

## Data and Code Availability

The NEU-DET, GC10-DET and X-SDD datasets are available from their respective originators or referenced public distributions.

The research repository serves as the accompanying resource for:

- Experimental notebooks.
- Supporting implementation code.
- Dataset partition definitions.
- Experimental result tables.
- Predictions and statistical analyses.
- Experimental configurations and run logs.

Supporting files should be consulted using the repository documentation and experiment identifiers.

Large intermediate feature arrays, model checkpoints and additional reproduction materials may be requested from the corresponding author, subject to availability and applicable dataset terms.

---

## Use of Artificial Intelligence Tools

Claude (Anthropic) was used to assist with writing and checking experimental code, statistical analyses, analyses of stored features and predictions, literature searches and initial manuscript preparation.

The human authors are responsible for reviewing the implementation, verifying the experimental results, interpreting the findings and ensuring the accuracy and integrity of the research.

AI tools are not listed as academic authors.

GitHub contributor attribution reflects software-development activity and does not constitute academic authorship.

---

## Authors

- **Kanchi K Sen**
- **R Pranav** — Corresponding author
- **Patrick Davis Jerry**
- **Nadera Beevi S** — Research supervisor

### Affiliation

Department of Master of Computer Applications  
TKM College of Engineering  
Affiliated to APJ Abdul Kalam Technological University  
Kollam, Kerala, India

### Correspondence

R Pranav

Email: 2507@tkmce.ac.in

---

## Acknowledgements

The authors thank the Department of Master of Computer Applications, TKM College of Engineering, Kollam, for providing facilities and support for this research.

---

## Funding

No funding was received for conducting this study.

---

## Competing Interests

The authors declare no competing interests relevant to the content of this study.

---

## Licence

A software licence has not yet been selected.

Until an explicit `LICENSE` file is added, the repository's original code and research materials remain subject to applicable copyright restrictions.

The datasets retain their respective originators' ownership, licensing conditions and usage terms.

---

## Citation

If you use this repository, please cite the accompanying manuscript.

```bibtex
@unpublished{sen2026metaldefectssl,
  author = {Sen, Kanchi K and Pranav, R and Jerry, Patrick Davis and Beevi S, Nadera},
  title = {When does self-supervised pretraining pay off? A controlled comparison with handcrafted features for steel surface defect classification},
  year = {2026},
  note = {Unpublished manuscript},
  url = {https://github.com/r-pranav-git/MetalDefectSSL}
}
```

See `CITATION.cff` for repository citation information.

The citation will be updated with the official publication details and DOI if the manuscript is accepted and published.

---

## References

- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. ICML.

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR. https://doi.org/10.1109/CVPR.2016.90

- Song, K., & Yan, Y. (2013). A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. Applied Surface Science, 285, 858–864. https://doi.org/10.1016/j.apsusc.2013.09.002

- Lv, X., Duan, F., Jiang, J.-J., Fu, X., & Gan, L. (2020). Deep metallic surface defect detection: The new benchmark and detection network. Sensors, 20(6), 1562. https://doi.org/10.3390/s20061562

- Feng, X., Gao, X., & Luo, L. (2021). X-SDD: A new benchmark for hot rolled steel strip surface defects detection. Symmetry, 13(4), 706. https://doi.org/10.3390/sym13040706

- Belila, D., Khaldi, B., & Aiadi, O. (2024). Wavelet texture descriptor for steel surface defect classification. Materials, 17(23), 5873. https://doi.org/10.3390/ma17235873

- de Boor, C. (2001). A practical guide to splines. Springer.

For the complete bibliography, refer to the accompanying research manuscript.

---

**MetalDefectSSL | METALYX Research Project | TKM College of Engineering, Kollam, India**
