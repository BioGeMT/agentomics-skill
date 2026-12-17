#!/usr/bin/env python3
"""Dry-run inference.py on a split and check what it writes.

Runs `python inference.py --input SPLIT/input --output TMP.csv --artifacts-dir ARTIFACTS` from a
fresh temporary working directory (with PYTHONDONTWRITEBYTECODE=1 so hidden relative paths fail and
training_artifacts/ is not dirtied), then applies the check_predictions schema. Mirrors Agentomics'
inference dry run on mini_train. Labels are read only by this checker, never passed to inference.py.
--keep-output copies the predictions only when every check passes.

  python check_inference.py --inference-script ATTEMPT/inference.py \
      --artifacts-dir TRAIN_ATTEMPT/training_artifacts --split-dir RUN/splits/split-0/mini_train \
      --dataset-dir RUN/dataset [--keep-output preds.csv]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import (ID, INPUT_DIR, LABELS_FILE, NUMERIC_LABEL, SCRIPT_TIMEOUT_SECONDS, Report,
                     load_metadata, read_labels, subprocess_env)
from check_predictions import check_predictions


def run_inference(script: Path, input_dir: Path, output: Path, artifacts: Path, python: str, timeout: int):
    with tempfile.TemporaryDirectory(prefix="agentomics-infer-") as cwd:
        cmd = [python, str(script.resolve()), "--input", str(input_dir.resolve()),
               "--output", str(output.resolve()), "--artifacts-dir", str(artifacts.resolve())]
        return subprocess.run(cmd, cwd=cwd, env=subprocess_env(), capture_output=True, text=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inference-script", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, required=True, help="split folder with input/ and labels.csv")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable, help="interpreter of the run environment")
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS, help="seconds")
    ap.add_argument("--keep-output", type=Path, help="copy the predictions here only if every check passes")
    args = ap.parse_args()
    report = Report("check_inference")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    labels = report.run("split labels are valid", read_labels, args.split_dir / LABELS_FILE, NUMERIC_LABEL, True)
    if meta is None or labels is None:
        return report.finish()
    with tempfile.TemporaryDirectory(prefix="agentomics-preds-") as tmp:
        output = Path(tmp) / "predictions.csv"
        try:
            result = run_inference(args.inference_script, args.split_dir / INPUT_DIR, output,
                                   args.artifacts_dir, args.python, args.timeout)
        except subprocess.TimeoutExpired:
            report.check("inference.py finishes within the timeout", False, f"{args.timeout}s")
            return report.finish()
        tail = (result.stderr or result.stdout)[-2000:]
        if not report.check("inference.py exits 0 from a fresh working directory", result.returncode == 0, tail):
            return report.finish()
        checked = check_predictions(report, output, set(labels[ID]), meta)
        if args.keep_output and report.ok and checked is not None and output.is_file():
            args.keep_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output, args.keep_output)
            report.data = {"predictions": str(args.keep_output)}
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
