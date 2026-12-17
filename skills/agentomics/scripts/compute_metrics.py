#!/usr/bin/env python3
"""Compute Agentomics task metrics from saved predictions and a split's labels.

Definitions are those of Agentomics (utils/ml_tasks): classification ACC, F1 (macro), MCC from
`prediction`; AUROC and AUPRC from probabilities (binary: probability_1; multiclass: one-vs-rest
AUROC and macro AUPRC); LOG_LOSS with probabilities clipped to [1e-15, 1-1e-15]. Regression MSE,
RMSE, MAE, MAPE, PEARSON, SPEARMAN, R2 (non-finite correlations become 0.0). Predictions are joined
to labels by id. A metric that cannot be computed is reported unavailable with the reason.

  python compute_metrics.py --predictions preds.csv --labels SPLIT/labels.csv --dataset-dir RUN/dataset \
      --split validation --output metrics.json [--expect metrics_reported.json --tolerance 1e-9]

--expect verifies every metric key for the chosen --split, so a file holding several splits can be passed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from _common import (ID, METRIC_TOLERANCE, NUMERIC_LABEL, PREDICTION, Report, classification_metrics,
                     fail_usage, is_finite_number, load_metadata, parse_int_series,
                     probability_columns, read_labels, read_strict_csv, regression_metrics)


def score(predictions: Path, labels: Path, meta: dict) -> dict:
    preds = read_strict_csv(predictions)
    if ID not in preds.columns or PREDICTION not in preds.columns:
        raise ValueError(f"predictions file must contain columns {ID} and {PREDICTION}")
    if NUMERIC_LABEL in preds.columns:
        raise ValueError(f"predictions file must not contain {NUMERIC_LABEL} column")
    truth = read_labels(labels, NUMERIC_LABEL, numeric=True)
    if preds[ID].duplicated().any():
        dups = preds[ID][preds[ID].duplicated()].drop_duplicates().head(10).tolist()
        raise ValueError(f"predictions contain duplicate ids: {dups}")
    pred_ids = set(preds[ID])
    truth_ids = set(truth[ID])
    if pred_ids != truth_ids:
        missing = sorted(truth_ids - pred_ids)[:10]
        extra = sorted(pred_ids - truth_ids)[:10]
        raise ValueError(f"prediction ids do not match label ids (missing: {missing}; extra: {extra})")
    if meta["task_type"] == "classification":
        cols = probability_columns(preds.columns)
        if not cols:
            raise ValueError("no probability_K columns")
        merged = truth.merge(preds[[ID, PREDICTION, *cols]], on=ID, how="inner", validate="one_to_one")
        y_true = parse_int_series(merged[NUMERIC_LABEL], NUMERIC_LABEL)
        y_pred = parse_int_series(merged[PREDICTION], PREDICTION)
        return classification_metrics(y_true, y_pred, merged[cols].to_numpy(float))
    merged = truth.merge(preds[[ID, PREDICTION]], on=ID, how="inner", validate="one_to_one")
    y_true = pd.to_numeric(merged[NUMERIC_LABEL], errors="raise").astype(float)
    y_pred = pd.to_numeric(merged[PREDICTION], errors="raise").astype(float)
    return regression_metrics(y_true, y_pred)


def _load_expect(path: Path, split: str) -> dict:
    if not path.is_file():
        raise ValueError(f"expected metrics file does not exist: {path}")
    try:
        raw = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    prefix = f"{split}/"
    return {k: v for k, v in raw.items() if k.startswith(prefix)}


def _is_unavailable(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("unavailable"), str) and bool(value["unavailable"].strip())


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
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        fail_usage(f"--tolerance must be a finite non-negative float, got {args.tolerance}")
    report = Report("compute_metrics")
    expected_before_write = None
    if args.expect:
        expected_before_write = report.run("expected metrics file is valid JSON", _load_expect, args.expect, args.split)
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    values = report.run("metrics computed from saved predictions", score, args.predictions, args.labels, meta) if meta else None
    if values is None:
        return report.finish()
    named = {f"{args.split}/{k}": v for k, v in values.items()}
    report.data = {"metrics": named}
    if args.expect and expected_before_write is not None:
        missing_keys = sorted(set(named) - set(expected_before_write))
        extra_keys = sorted(set(expected_before_write) - set(named))
        report.check(f"reported metrics include every {args.split}/ metric key", not missing_keys and not extra_keys,
                     f"missing: {missing_keys}; extra: {extra_keys}")
        mismatches = []
        for key, actual in named.items():
            if key not in expected_before_write:
                continue
            claimed = expected_before_write[key]
            if _is_unavailable(actual):
                if not _is_unavailable(claimed):
                    mismatches.append(f"{key}: reported {claimed}, recomputed {actual}")
            elif not is_finite_number(actual) or not is_finite_number(claimed) or abs(actual - claimed) > args.tolerance:
                mismatches.append(f"{key}: reported {claimed}, recomputed {actual}")
        report.check(f"reported metrics match within {args.tolerance}", not mismatches, "; ".join(mismatches[:10]))
    if args.output and report.ok:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(named, indent=2) + "\n")
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
