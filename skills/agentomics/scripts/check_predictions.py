#!/usr/bin/env python3
"""Check a predictions CSV against the Agentomics prediction schema.

Classification: exactly id,prediction,probability_0..probability_{K-1}; prediction is a class id
from label_to_scalar; probabilities are finite, in [0, 1] and sum to 1 (within 1e-6) per row.
Regression: exactly id,prediction with finite numbers. In both cases ids are non-empty, unique,
without leading/trailing whitespace, and equal to the ids of the split that was predicted.

  python check_predictions.py --predictions preds.csv --labels SPLIT/labels.csv --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import (ID, NUMERIC_LABEL, PREDICTION, PROBABILITY_PREFIX, PROBABILITY_SUM_TOLERANCE,
                     Report, class_ids, load_metadata, read_labels, read_strict_csv)


def check_predictions(report: Report, predictions: Path, expected_ids: set[str], meta: dict) -> pd.DataFrame | None:
    start = len(report.checks)
    if not report.check("predictions file exists", predictions.is_file(), str(predictions)):
        return None
    try:
        df = read_strict_csv(predictions)
    except ValueError as exc:
        report.check("predictions file parses as CSV", False, str(exc))
        return None
    if meta["task_type"] == "classification":
        k = len(class_ids(meta))
        expected = [ID, PREDICTION] + [f"{PROBABILITY_PREFIX}{i}" for i in range(k)]
    else:
        expected = [ID, PREDICTION]
    if not report.check("header is exactly " + ",".join(expected), list(df.columns) == expected,
                        f"found {list(df.columns)}"):
        return None
    raw_ids = df[ID]
    ids = raw_ids.str.strip()
    report.check("ids are non-empty", not (ids == "").any())
    ws_ids = raw_ids[(ids != "") & (raw_ids != ids)].drop_duplicates().head(10).tolist()
    report.check("ids have no leading or trailing whitespace", not ws_ids, f"whitespace ids: {ws_ids}")
    dups = ids[ids.duplicated()].drop_duplicates().head(10).tolist()
    report.check("ids are unique", not dups, f"duplicates: {dups}")
    missing, extra = sorted(expected_ids - set(raw_ids))[:10], sorted(set(raw_ids) - expected_ids)[:10]
    report.check("one prediction for every sample and no others", not missing and not extra,
                 f"missing: {missing}; extra: {extra}")
    values = df[expected[1:]].apply(pd.to_numeric, errors="coerce")
    all_finite = bool(np.isfinite(values.to_numpy(float)).all())
    report.check("all prediction values are finite numbers", all_finite)
    if meta["task_type"] == "classification" and all_finite:
        pred = values[PREDICTION]
        allowed = set(class_ids(meta))
        bad = sorted(set(pred.unique()) - allowed)[:10]
        report.check("predictions are integer class ids", bool((pred == pred.round()).all()) and not bad, f"invalid: {bad}")
        probs = values[expected[2:]].to_numpy(float)
        report.check("probabilities lie in [0, 1]", bool(((probs >= 0) & (probs <= 1)).all()))
        worst = float(np.abs(probs.sum(axis=1) - 1).max()) if len(probs) else 0.0
        report.check("probabilities sum to 1 within 1e-6", worst <= PROBABILITY_SUM_TOLERANCE, f"largest deviation {worst:.3g}")
    return df if all(c["ok"] for c in report.checks[start:]) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="labels.csv of the predicted split (ids only are used)")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="prepared dataset with dataset_metadata.json")
    args = ap.parse_args()
    report = Report("check_predictions")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    labels = report.run("labels file is valid", read_labels, args.labels, NUMERIC_LABEL, True)
    if meta is not None and labels is not None:
        check_predictions(report, args.predictions, set(labels[ID]), meta)
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
