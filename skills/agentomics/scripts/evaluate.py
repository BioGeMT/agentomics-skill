#!/usr/bin/env python3
"""Run deterministic evaluation of inference.py on validation and train splits.

Mirrors Agentomics' ValidationEvaluationStep: runs inference.py from a fresh working directory on
validation then train, validates every prediction file against the schema, and computes all task
metrics. Writes eval_predictions_<split>.csv, metrics_<split>.json and the combined metrics.json
into --output-dir only after every split succeeds.

  python evaluate.py --inference-script ITER/infer/attempt-1/inference.py \
      --artifacts-dir ITER/train/attempt-1/training_artifacts \
      --split-dir RUN/splits/split-0 --dataset-dir RUN/dataset \
      --output-dir ITER/evaluate/attempt-1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import sklearn

from _common import (ID, INPUT_DIR, LABELS_FILE, NUMERIC_LABEL, SCRIPT_TIMEOUT_SECONDS, TRAIN,
                     VALIDATION, Report, fail_usage, load_metadata, read_labels)
from check_inference import run_inference
from check_predictions import check_predictions
from compute_metrics import score


def _atomic_write_text(dest: Path, content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copyfile(src: Path, dest: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with src.open("rb") as inp, os.fdopen(fd, "wb") as out:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inference-script", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, required=True, help="split folder containing validation/ and train/")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True, help="directory where predictions and metrics.json are written")
    ap.add_argument("--splits", nargs="+", default=[VALIDATION, TRAIN],
                    help="subfolders under --split-dir to evaluate in order (default: validation train)")
    ap.add_argument("--python", default=sys.executable, help="interpreter of the run environment")
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS, help="seconds per split")
    args = ap.parse_args()
    if not args.split_dir.is_dir():
        fail_usage(f"not a directory: {args.split_dir}")
    report = Report("evaluate")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    if not report.check("inference script exists", args.inference_script.is_file(), str(args.inference_script)):
        return report.finish()
    if not report.check("artifacts directory exists", args.artifacts_dir.is_dir(), str(args.artifacts_dir)):
        return report.finish()
    if meta is None:
        return report.finish()

    staged_predictions: dict[str, Path] = {}
    split_metrics: dict[str, dict] = {}
    combined_metrics: dict[str, object] = {}
    logs: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="agentomics-eval-") as tmp:
        tmp_dir = Path(tmp)
        for split_name in args.splits:
            split_path = args.split_dir / split_name
            labels = report.run(f"{split_name} labels are valid", read_labels,
                                split_path / LABELS_FILE, NUMERIC_LABEL, True)
            if labels is None:
                return report.finish()
            pred_path = tmp_dir / f"eval_predictions_{split_name}.csv"
            try:
                result = run_inference(args.inference_script, split_path / INPUT_DIR, pred_path,
                                       args.artifacts_dir, args.python, args.timeout)
            except subprocess.TimeoutExpired:
                report.check(f"{split_name} inference finishes within the timeout", False, f"{args.timeout}s")
                return report.finish()
            tail = (result.stderr or result.stdout)[-2000:]
            if tail:
                logs[split_name] = tail
            if not report.check(f"{split_name} inference exits 0 from a fresh working directory",
                                result.returncode == 0, tail):
                return report.finish()
            checked = check_predictions(report, pred_path, set(labels[ID]), meta)
            if checked is None:
                return report.finish()
            values = report.run(f"{split_name} metrics computed from saved predictions",
                                score, pred_path, split_path / LABELS_FILE, meta)
            if values is None:
                return report.finish()
            named = {f"{split_name}/{k}": v for k, v in values.items()}
            split_metrics[split_name] = named
            combined_metrics.update(named)
            staged_predictions[split_name] = pred_path

        if report.ok:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            published_predictions = {}
            for split_name, staged in staged_predictions.items():
                dest = args.output_dir / staged.name
                _atomic_copyfile(staged, dest)
                published_predictions[split_name] = str(dest)
                _atomic_write_text(
                    args.output_dir / f"metrics_{split_name}.json",
                    json.dumps(split_metrics[split_name], indent=2) + "\n",
                )
            metrics_path = args.output_dir / "metrics.json"
            _atomic_write_text(metrics_path, json.dumps(combined_metrics, indent=2) + "\n")
            report.data = {
                "metrics": combined_metrics,
                "metrics_file": str(metrics_path),
                "predictions": published_predictions,
                "python": args.python,
                "sklearn_version": sklearn.__version__,
            }
            if logs:
                report.data["logs"] = logs
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
