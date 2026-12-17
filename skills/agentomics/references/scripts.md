# Training, inference and metric interfaces

## train.py

Save `train.py` directly in the train attempt directory, with model outputs in a sibling `training_artifacts/` folder. It accepts exactly:

```text
python train.py --train-data TRAIN_SPLIT --validation-data VALIDATION_SPLIT --artifacts-dir ARTIFACTS
```

Split arguments point at split folders containing `input/` and `labels.csv`. Accept `--validation-data` even if unused. For a model trained in rounds or epochs, apply the early stopping and checkpoint choice the design specifies; a design may keep validation for reporting only. Fit every transformation, vocabulary, scaler or feature selector on the training split only.

`--artifacts-dir` receives only what inference needs: model files, tokenizers, fitted preprocessing, small metadata and small copied source files. No caches, full split tensors, downloaded packages, foundation-model weights or diagnostic dumps. Keep temporary caches in a named folder inside the attempt directory and delete them before finishing. Artifacts are real files, not symlinks.

Print progress at real epoch/round boundaries when the training library exposes them, including the validation value of the primary metric when computed. If the library exposes no progress hooks, print one line stating so and a final summary.

## inference.py

Save `inference.py` in the infer attempt directory. It accepts exactly:

```text
python inference.py --input INPUT_DIRECTORY --output PREDICTIONS_CSV --artifacts-dir ARTIFACTS
```

`--input` is a split's `input/` folder only; inference never reads `labels.csv` or depends on any split path. Make `--artifacts-dir` required, with no default path written into the script, and use whatever directory is supplied; artifact filenames are fixed. Rebuild the same representation using artifacts saved by training. Produce one row per input sample and preserve IDs exactly.

## Portability rules

Generated `train.py` and `inference.py`:

- reference no other iteration or attempt directory, in code, comments or docstrings (the check reads the whole file), no `iteration-` path, no split path and no `supplementary/` path. Copy reused files into the current attempt directory;
- contain no absolute paths into the run workspace;
- are regular files, not symlinks;
- run with the run's recorded Python environment and declared packages.

Check these with a text search and a run from a different working directory before returning.

## Prediction schema

Classification: `id,prediction,probability_0,...,probability_K-1`. `prediction` is the integer class ID from `label_to_scalar`; probability columns follow sorted class IDs. Values are finite, probabilities lie in `[0, 1]`, and each row sums to one within `1e-6`.

Regression: `id,prediction` with finite numbers.

Check with executed code: header exactly as above, IDs nonempty and unique, ID set equal to the IDs in the input folder (and to `labels.csv` when a labelled split is used for checking), predicted classes valid.

## Metrics

Compute metrics from saved predictions joined by ID to the split's `labels.csv` (`numeric_label`). Use scikit-learn definitions and record the package version.

| Task | Metric names (direction) |
| --- | --- |
| Classification | `ACC`, `F1` macro, `MCC` from `prediction` (higher better); `AUROC`, `AUPRC` from probabilities, binary uses `probability_1`, multiclass uses one-vs-rest AUROC and macro AUPRC (higher better); `LOG_LOSS` with probabilities clipped to `[1e-15, 1-1e-15]` (lower better) |
| Regression | `MSE`, `RMSE`, `MAE`, `MAPE` (lower better); `PEARSON`, `SPEARMAN`, `R2` (higher better); nonfinite correlations reported as `0.0` |

Report each value as `<split>/<METRIC>`, for example `validation/AUROC`. A metric that cannot be computed (for example a single-class split) is reported unavailable with the reason, never imputed.
