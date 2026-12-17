# Results

This folder will hold the result tables, per-image predictions, logs and figures behind the manuscript. Every file here should be an unmodified output of a notebook in `notebooks/paper/`.

## Status

| Folder | Contents | Status |
|---|---|---|
| `figures/from_notebooks/` | Figures extracted byte-for-byte from the saved outputs of the `paper/` notebooks (confusion matrices, correlation heat map, label-budget curves, resplit box plot) | **Present** |
| `exp11/` | `experiment_11_final_test_results.csv`, `experiment_11_feature_importance.csv`, zero-descriptor and coverage tables | *Awaiting upload* |
| `exp12/` | Unified B-spline vs SimCLR tables, predictions, run configuration (checkpoint metadata) | *Awaiting upload* |
| `exp13/` | `reports/` (test results, McNemar/Holm, bootstrap, correlation, coverage), `predictions/` (per-image test predictions for all 11 representations), `run_log.json` | *Awaiting upload* |
| `exp14/` | Contents of `Experiment_14_results.zip`: `reports/` (`exp0_`…`exp5_` CSVs), `predictions/`, `figures/`, `logs/run_log.json` | *Awaiting upload* |
| `exp15/` | Contents of `Experiment_15_results.zip`: `reports/A_*.csv`, `predictions/A_*.csv`, `logs/run_log.json` | *Awaiting upload* |
| `exp15/partB_xsdd/` | `B_X-SDD_results.csv`, `B_X-SDD_paired_tests.csv`, `B_X-SDD_test_predictions.csv`, `B_zero_descriptor_rates.csv`, `B_simclr_training_loss.csv`, `logs/partB_locked_configuration.json`, plus the **executed** copy of notebook 15 with Part B outputs | *Awaiting upload* (manuscript Table 9) |
| `timing/` | CPU feature-extraction timing script and its output (manuscript §2.13 and Table 10) | *Awaiting upload* |

Until the uploads arrive, a manuscript number is traceable only if a saved notebook output shows it. `docs/manuscript_traceability.md` lists which numbers those outputs show and which still depend on files from Drive.

Feature caches (`*.npz`) and the SimCLR checkpoint (`*.pth`, about 45 MB) are not planned for the repository; the manuscript says they are available on request. If you do add them, use Git LFS or a release asset.
