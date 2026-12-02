#!/usr/bin/env python3
"""Decide whether an evaluated iteration becomes the new best model.

Mirrors Agentomics' best-iteration rule: no validation/<METRIC> value -> not best; no current
best -> best; a different split identity from the current best -> best without comparing
scores; same split -> best only on strict improvement in the metric's direction (ties keep the
current best).

  python compare_best.py --metric AUROC --dataset-dir RUN/dataset \
      --candidate it-2/metrics.json --candidate-split split-0 [--best best/metrics.json --best-split split-0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import Report, higher_is_better, load_metadata


def decide(metric: str, task_type: str, candidate: dict, candidate_split: str,
           best: dict | None, best_split: str | None) -> tuple[bool, str]:
    key = f"validation/{metric}"
    value = candidate.get(key)
    if not isinstance(value, (int, float)):
        return False, f"candidate has no numeric {key}"
    if best is None:
        return True, "no current best"
    if candidate_split != best_split:
        return True, f"split changed ({best_split} -> {candidate_split}); scores are not comparable"
    current = best.get(key)
    if not isinstance(current, (int, float)):
        return True, f"current best has no numeric {key}"
    better = value > current if higher_is_better(task_type, metric) else value < current
    return better, f"{key}: candidate {value} vs best {current}" + ("" if better else " (no strict improvement)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", required=True, help="primary metric, e.g. AUROC or MAE")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True, help="metrics JSON from compute_metrics.py")
    ap.add_argument("--candidate-split", required=True, help="split identity, e.g. split-0")
    ap.add_argument("--best", type=Path, help="metrics JSON of the current best, if any")
    ap.add_argument("--best-split")
    args = ap.parse_args()
    report = Report("compare_best")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    if meta is None:
        return report.finish()
    try:
        higher_is_better(meta["task_type"], args.metric)
    except ValueError as exc:
        report.check("metric is valid for the task", False, str(exc))
        return report.finish()
    best = json.loads(args.best.read_text()) if args.best else None
    new_best, reason = decide(args.metric, meta["task_type"], json.loads(args.candidate.read_text()),
                              args.candidate_split, best, args.best_split)
    report.data = {"new_best": new_best, "reason": reason}
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
