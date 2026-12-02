#!/usr/bin/env python3
"""Check a staged best-model export before it replaces best/.

Checks the export layout (model_training/train.py, model_training/training_artifacts/,
model_inference/inference.py, runtime_info/, manifest.md), that manifest.md lists the SHA-256 of
every exported file, that nothing is a symlink or cache, and that running the exported
inference.py from a fresh working directory on the validation input reproduces the evaluated
predictions: identical ids and classes, probabilities or values within the tolerance.

  python check_export.py --export-dir RUN/best-staging --validation-split RUN/splits/split-0/validation \
      --evaluated-predictions ITER/evaluate/attempt-1/validation_predictions.csv --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from _common import METRIC_TOLERANCE, SCRIPT_TIMEOUT_SECONDS
from _common import ID, INPUT_DIR, LABELS_FILE, NUMERIC_LABEL, PREDICTION, Report, load_metadata, read_labels
from check_inference import run_inference
from check_predictions import check_predictions

REQUIRED = ["model_training/train.py", "model_training/training_artifacts", "model_inference/inference.py",
            "runtime_info", "manifest.md"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--validation-split", type=Path, required=True)
    ap.add_argument("--evaluated-predictions", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=METRIC_TOLERANCE)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS)
    args = ap.parse_args()
    report = Report("check_export")
    root = args.export_dir
    missing = [r for r in REQUIRED if not (root / r).exists()]
    report.check("export has the required layout", not missing, f"missing: {missing}")
    files = [p for p in root.rglob("*") if p.is_file() or p.is_symlink()]
    links = [str(p.relative_to(root)) for p in files if p.is_symlink()]
    report.check("exported files are regular files", not links, f"symlinks: {links[:10]}")
    caches = sorted({str(p.relative_to(root)) for p in root.rglob("*") if p.name in {"__pycache__", ".ipynb_checkpoints", ".cache"}})
    report.check("export holds no caches", not caches, f"{caches[:10]}")
    manifest = root / "manifest.md"
    if manifest.is_file():
        text = manifest.read_text()
        unlisted = [str(p.relative_to(root)) for p in files
                    if p != manifest and not p.is_symlink() and sha256(p) not in text]
        report.check("manifest.md lists the SHA-256 of every exported file", not unlisted, f"unlisted or changed: {unlisted[:10]}")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    labels = report.run("validation labels are valid", read_labels, args.validation_split / LABELS_FILE, NUMERIC_LABEL, True)
    if missing or meta is None or labels is None:
        return report.finish()
    with tempfile.TemporaryDirectory(prefix="agentomics-export-") as tmp:
        output = Path(tmp) / "predictions.csv"
        result = run_inference(root / "model_inference/inference.py", args.validation_split / INPUT_DIR, output,
                               root / "model_training/training_artifacts", args.python, args.timeout)
        if not report.check("exported inference.py runs from a fresh working directory", result.returncode == 0,
                            (result.stderr or result.stdout)[-2000:]):
            return report.finish()
        fresh = check_predictions(report, output, set(labels[ID]), meta)
        if fresh is not None:
            _compare(report, fresh, args.evaluated_predictions, meta, args.tolerance)
    return report.finish()


def _compare(report: Report, fresh: pd.DataFrame, evaluated_path: Path, meta: dict, tol: float) -> None:
    evaluated = pd.read_csv(evaluated_path, dtype=str, keep_default_na=False)
    if not report.check("evaluated predictions have the same columns", list(evaluated.columns) == list(fresh.columns),
                        f"{list(evaluated.columns)} vs {list(fresh.columns)}"):
        return
    a = fresh.set_index(ID).sort_index()
    b = evaluated.set_index(ID).sort_index()
    if not report.check("same ids as the evaluated predictions", a.index.equals(b.index)):
        return
    av, bv = a.apply(pd.to_numeric).to_numpy(float), b.apply(pd.to_numeric).to_numpy(float)
    if meta["task_type"] == "classification":
        same = bool((a[PREDICTION].astype(float) == b[PREDICTION].astype(float)).all())
        report.check("same predicted classes", same)
        av, bv = av[:, 1:], bv[:, 1:]
    worst = float(np.abs(av - bv).max()) if av.size else 0.0
    report.check(f"values reproduce within {tol}", worst <= tol, f"largest difference {worst:.3g}")


if __name__ == "__main__":
    raise SystemExit(main())
