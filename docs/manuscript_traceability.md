# Manuscript traceability

For each result in the submitted manuscript (version r0), this table gives where it can be checked against a saved output in this repository. "Shown" means the value appears in a notebook's saved cell output. "Pending" means the notebook computes it, but the value only exists in a result file that has not been uploaded yet (see `results/README.md`).

Checked on 2026-12-17 against the notebooks in `notebooks/paper/` (nb = notebook).

| Manuscript item | Value(s) | Where | Status |
|---|---|---|---|
| Split sizes and hash (§2.1, Table 1) | 1,151 / 288 / 360; `31aa935d6ccb…` | nb12–15, split cells | Shown |
| Duplicate image (§2.1) | `patches_101` = `patches_105` | `datasets/README.md` (MD5) | Shown |
| SimCLR pretrained on the 1,151 training images (§2.8) | checkpoint SHA `b76610a8…` | nb12 cell 10 ("all metadata checks passed") | Shown |
| Table 2: zero B-spline descriptors | e.g. inclusion 156/192, 47/60, 36/48 | nb11 cell 16; nb13 cell 26 | Shown |
| §3.1 CLAHE variant | 79.51% (229/288) | nb11 cell 28 (`CLAHE4_reconstructed`, 0.795139) | Shown; the notebook calls it a reconstruction of an earlier run |
| Table 3: headline rows | B-spline 77.78, EAMSC-BS 92.71, SimCLR 92.71; classifiers | nb13 cell 17; nb14 cell 6 | Shown |
| Table 3: other ablation rows | | nb13 cell 17 (display truncated) | Partly shown; full table pending (`exp13 reports`) |
| Table 4: McNemar / Holm / bootstrap | | nb13 cells 19, 21 (display truncated) | Partly shown; pending |
| Table 5 and Figure 4: class-wise results, confusion matrices | EAMSC-BS 45/45/42/40/48/47, SimCLR 47/38/47/42/48/45 | `results/figures/from_notebooks/nb13_confusion_*.png` | Shown |
| §3.3 correlated feature pairs | 65 of 1,275 with \|r\| > 0.95 | nb13 cell 24 (heat map only) | Pending |
| Table 6: fusion | 97.57 (LR C=1), 95.14, 95.49, 97.92; b/c 17/3, 13/6, 13/5, 16/1, 18/4 | nb14 cell 8 | Shown |
| §3.6 ten splits | 96.32 ± 1.08, 93.58 ± 1.10, 91.39 ± 1.83; +2.74 (10/10) | nb14 cell 12 | Shown |
| §3.6 label budgets | k=10: 89.93 / 85.80 / 81.11 / 69.76; EAMSC 76.74 → 90.83 | nb14 cell 10; `nb14_label_budget_curves.png` | Shown |
| §3.6 "58 of 60 draws" | | nb14 (`exp2_few_label_raw.csv`) | Pending |
| Table 7: fixed-split accuracies | LBP 98.26, GLCM 97.57, HOG 89.93, ImageNet 99.65 | nb14 cell 14 | Shown |
| Table 7: ten-split means for LBP, GLCM, HOG, ImageNet | | nb14 (`exp4_all_representations_resplit_summary.csv`) | Pending |
| Table 7 / Table 10: CPU extraction times | 1,994 / 194 ms; 105 / 95 ms | timing script (not in repository) | Pending |
| §3.10 SimCLR training time | 66.8 s/epoch; ≈56 min for 50 epochs | nb14 cell 16 (65.5–72.9 s per epoch) | Shown |
| Table 8: fusion controls | all b/c, p, Holm p, Δ, wins | nb15 cells 6–8 | Shown |
| Table 9 and §3.9: X-SDD | all values | nb15 Part B; the saved copy here was run with `RUN_PART_B = False` | Pending (executed notebook and `B_X-SDD_*` files) |

## Computed but not reported in the manuscript

These come from the same runs and are recorded here for completeness.

- **Fixed-classifier label-budget setting** (nb14 cell 10, "B_fixed_LR_C1": logistic regression C = 1 with no validation selection). On all 1,151 training images: SimCLR 94.10%, EAMSC-BS 91.32%, fusion 97.57%. At 5 labels per class: SimCLR 80.76%, EAMSC-BS 68.89%, fusion 84.79%.
- **Permutation feature importance** for the EAMSC-BS variants, on the validation set (nb11 cell 28, `experiment_11_feature_importance.csv`, pending upload).
- **Mutual-information feature selection** (nb11 cell 26).
