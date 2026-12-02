#!/usr/bin/env python3
"""Compute Agentomics task metrics from saved predictions and a split's labels.

Definitions are those of Agentomics-ML (utils/ml_tasks): classification ACC, F1 (macro), MCC from
`prediction`; AUROC and AUPRC from probabilities (binary: probability_1; multiclass: one-vs-rest
AUROC and macro AUPRC); LOG_LOSS with probabilities clipped to [1e-15, 1-1e-15]. Regression MSE,
RMSE, MAE, MAPE, PEARSON, SPEARMAN, R2 (non-finite correlations become 0.0). Predictions are joined
to labels by id. A metric that cannot be computed is reported unavailable with the reason.

  python compute_metrics.py --predictions preds.csv --labels SPLIT/labels.csv --dataset-dir RUN/dataset \
      --split validation --output metrics.json [--expect metrics_reported.json --tolerance 1e-9]

--expect compares only the keys of the chosen --split, so a file holding several splits can be passed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _common import METRIC_TOLERANCE
from _common import (ID, NUMERIC_LABEL, PREDICTION, Report, classification_metrics, load_metadata,
                     probability_columns, read_labels, regression_metrics)


def score(predictions: Path, labels: Path, meta: dict) -> dict:
    preds = pd.read_csv(predictions, dtype={ID: str}, keep_default_na=False)
    truth = read_labels(labels, NUMERIC_LABEL, numeric=True)
    merged = truth.merge(preds, on=ID, how="left", validate="one_to_one")
    if merged[PREDICTION].isna().any():
        raise ValueError(f"{merged[PREDICTION].isna().sum()} labelled ids have no prediction")
    if meta["task_type"] == "classification":
        cols = probability_columns(preds.columns)
        if not cols:
            raise ValueError("no probability_K columns")
        return classification_metrics(merged[NUMERIC_LABEL].astype(int), merged[PREDICTION].astype(int),
                                      merged[cols].to_numpy(float))
    return regression_metrics(merged[NUMERIC_LABEL].astype(float), merged[PREDICTION].astype(float))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--split", default="validation", help="prefix for metric names, e.g. validation, train, test")
    ap.add_argument("--output", type=Path, help="write {'<split>/<METRIC>': value} JSON here")
    ap.add_argument("--expect", type=Path, help="JSON of reported metrics to verify")
    ap.add_argument("--tolerance", type=float, default=METRIC_TOLERANCE)
    args = ap.parse_args()
    report = Report("compute_metrics")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    values = report.run("metrics computed from saved predictions", score, args.predictions, args.labels, meta) if meta else None
    if values is None:
        return report.finish()
    named = {f"{args.split}/{k}": v for k, v in values.items()}
    report.data = {"metrics": named}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(named, indent=2) + "\n")
    if args.expect:
        reported = {k: v for k, v in json.loads(args.expect.read_text()).items() if k.startswith(f"{args.split}/")}
        report.check(f"reported metrics include {args.split}/ values", bool(reported))
        mismatches = []
        for key, claimed in reported.items():
            actual = named.get(key)
            if not isinstance(actual, float) or not isinstance(claimed, (int, float)) or abs(actual - claimed) > args.tolerance:
                mismatches.append(f"{key}: reported {claimed}, recomputed {actual}")
        report.check(f"reported metrics match within {args.tolerance}", not mismatches, "; ".join(mismatches[:10]))
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
