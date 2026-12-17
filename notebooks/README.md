# Notebooks

All notebooks are kept exactly as executed, with their saved outputs. Files were only moved or renamed (with `git mv`, so their history is preserved), never edited.

## `paper/`: notebooks behind the submitted manuscript

Run them in numerical order. Each one checks the frozen seed-42 split (SHA-256 prefix `31aa935d6ccb`) and the filename order of every cached feature file before it uses them.

| Notebook | Original filename | Manuscript content |
|---|---|---|
| `11_eamsc_bs_feature_extraction.ipynb` | `METALYX_Experiment_11_Advanced_BSpline_Optimization_FIXED (1).ipynb` | Definition and extraction of EAMSC-BS (B-spline, edge, multiscale-curvature and geometry groups); writes `bspline_*_claheNone.npz` and `eamsc_blocks_*.npz`; zero-descriptor diagnostic (Table 2); CLAHE variant (§3.1). Also contains a mutual-information feature-selection experiment that is **not** reported in the manuscript. |
| `12_unified_bspline_vs_simclr.ipynb` | `METALYX_Experiment_12_Unified_BSpline_vs_SimCLR (1).ipynb` | Verifies the original 10-D B-spline descriptor and the SimCLR checkpoint provenance (pretrained on the 1,151 training images only; checkpoint SHA-256 `b76610a8…`); writes the `simclr512_*` embedding caches. |
| `13_unified_statistical_validation.ipynb` | `METALYX_Experiment_13_Unified_Statistical_Validation (1).ipynb` | Unified comparison and feature-group ablation: Tables 3–5, Figures 3–4, McNemar/Holm and bootstrap analyses, correlation analysis. |
| `14_fusion_resplits_label_budget_baselines.ipynb` | `METALYX_Experiment_14_Strengthening (2).ipynb` | Fusion (Table 6), ten resampled splits and label budgets (§3.6, Figure 5), LBP/GLCM/HOG/ImageNet baselines (Table 7), SimCLR training-time estimate (§3.10). |
| `15_fusion_controls_and_xsdd.ipynb` | `METALYX_Experiment_15_Fusion_Controls (1).ipynb` | Pre-specified fusion controls (Table 8). Part B, the locked X-SDD evaluation (Table 9), is in this notebook, but **this saved copy was run with `RUN_PART_B = False`, so Table 9 has no saved output here** (see `results/README.md`). |

The notebooks were written for Google Colab and expect the project folder at `/content/drive/MyDrive/METALYX 2.0/`. See the repository README for running them elsewhere.

Not yet in the repository, though the manuscript relies on them: the notebook that pretrained the SimCLR checkpoint, the CPU feature-extraction timing benchmark (§2.13, Table 10), and the executed Part B of notebook 15.

## `archive/`: development history (superseded)

These notebooks are **not** the source of any manuscript number. They used earlier splits, earlier protocols, or an exploratory SimCLR checkpoint pretrained on all 1,440 official-training images (manuscript §2.11). They are kept so the development history can be traced. Approximate chronological order (from commit history):

| Notebook | What it was |
|---|---|
| `01_dataset_preprocessing.ipynb` | First dataset loading and preprocessing |
| `02_simclr_training.ipynb`, `02_simclr_training_v1.ipynb`, `02_simclr_training_v2.ipynb` | Early SimCLR implementations and training runs |
| `03_downstream_classification.ipynb`, `03_downstream_classification_Corrected (1).ipynb` | Early downstream classification of SimCLR features |
| `METALYX_Notebook_1_BSpline_Only (1).ipynb` | Early B-spline-only baseline |
| `METALYX_Corrected_Fair_Comparison.ipynb` | Early three-way comparison (source of the old README's 95.28% validation result) |
| `METALYX_Notebook_2_SimCLR_BSpline_Fusion (1).ipynb` | Early SimCLR + B-spline fusion |
| `05_shufflenet_simclr.ipynb` | ShuffleNetV2 SimCLR variant (not in the manuscript) |
| `Metalyx_Curve_Detection.ipynb` | Exploratory contour/curve detection |
| `METALYX_2_0_Final_Fair_Comparison_Corrected.ipynb` | METALYX 2.0 pipeline: duplicate audit, split freezing and verification, SimCLR retraining on internal-training images, quantum-neural-network (QNN) experiments. The QNN work is **not** in the manuscript. |
