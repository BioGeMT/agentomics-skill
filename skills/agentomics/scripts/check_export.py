#!/usr/bin/env python3
"""Check a staged best-model export before it replaces best/.

Checks the export layout (model_training/train.py, model_training/training_artifacts/,
model_inference/inference.py, runtime_info/, metrics.json, manifest.md), that manifest.md pairs
every exported file path with its exact SHA-256 (with no missing, stale or duplicate entries),
that nothing is a symlink or cache, and that running the exported inference.py from a fresh working
directory on the validation input reproduces the evaluated predictions: identical ids and classes,
probabilities or values within the tolerance.

  python check_export.py --export-dir RUN/best-staging --validation-split RUN/splits/split-0/validation \
      --evaluated-predictions ITER/evaluate/attempt-1/eval_predictions_validation.csv --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from _common import (EXPORT_PREDICTION_TOLERANCE, ID, INPUT_DIR, LABELS_FILE, NUMERIC_LABEL,
                     PREDICTION, SCRIPT_TIMEOUT_SECONDS, Report, fail_usage, load_metadata,
                     read_labels, subprocess_env)
from check_inference import run_inference
from check_predictions import check_predictions

REQUIRED_FILES = [
    "model_training/train.py",
    "model_inference/inference.py",
    "metrics.json",
    "manifest.md",
]
REQUIRED_DIRS = [
    "model_training/training_artifacts",
    "runtime_info",
]
HEX64_EXACT_RE = re.compile(r"[0-9a-fA-F]{64}")
PATH_HASH_RE = re.compile(r"^(?:[-*+]\s+)?(.+?)(?:\s*[:=]\s*|\s+)`?([0-9a-fA-F]{64})`?\s*$")
HASH_PATH_RE = re.compile(r"^(?:[-*+]\s+)?`?([0-9a-fA-F]{64})`?\s+\*?(.+?)\s*$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_manifest_path(raw: str) -> str:
    cleaned = raw.strip().strip("`*\"'")
    cleaned = cleaned.removeprefix("./")
    return cleaned.replace("\\", "/")


def _parse_manifest_entries(text: str) -> tuple[dict[str, str], list[str]]:
    """Extract (path -> sha256) pairs from manifest.md lines; report duplicates."""
    entries: dict[str, str] = {}
    duplicates: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        path_token = ""
        digest = ""
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            hash_cells = [c.strip("` ") for c in cells if HEX64_EXACT_RE.fullmatch(c.strip("` "))]
            path_cells = [c for c in cells if c and not HEX64_EXACT_RE.fullmatch(c.strip("` "))]
            if len(hash_cells) == 1 and path_cells:
                digest = hash_cells[0].lower()
                path_token = _normalize_manifest_path(path_cells[0])
        else:
            m = PATH_HASH_RE.match(line)
            if m:
                path_token = _normalize_manifest_path(m.group(1).rstrip(":= \t|`\"'"))
                digest = m.group(2).lower()
            else:
                m = HASH_PATH_RE.match(line)
                if m:
                    digest = m.group(1).lower()
                    path_token = _normalize_manifest_path(m.group(2).lstrip(":= \t|`\"'"))
        if not path_token or not digest or path_token == "manifest.md":
            continue
        if path_token in entries:
            duplicates.append(path_token)
        entries[path_token] = digest
    return entries, duplicates


def _manifest_problems(root: Path, files: list[Path]) -> list[str]:
    manifest = root / "manifest.md"
    if not manifest.is_file() or manifest.is_symlink():
        return ["manifest.md missing or symlink"]
    entries, duplicates = _parse_manifest_entries(manifest.read_text(encoding="utf-8", errors="replace"))
    actual = {str(p.relative_to(root).as_posix()): sha256(p)
              for p in files if p != manifest and not p.is_symlink()}
    problems = []
    if duplicates:
        problems.append(f"duplicate entries: {sorted(set(duplicates))[:5]}")
    missing = sorted(set(actual) - set(entries))
    if missing:
        problems.append(f"unlisted files: {missing[:5]}")
    stale = sorted(set(entries) - set(actual))
    if stale:
        problems.append(f"stale entries: {stale[:5]}")
    mismatched = sorted(k for k in set(actual) & set(entries) if actual[k] != entries[k])
    if mismatched:
        problems.append(f"hash mismatch: {mismatched[:5]}")
    return problems


def _check_manifest(report: Report, root: Path, files: list[Path]) -> None:
    manifest = root / "manifest.md"
    if not manifest.is_file() or manifest.is_symlink():
        return
    problems = _manifest_problems(root, files)
    report.check("manifest.md lists the exact path and SHA-256 of every exported file", not problems,
                 "; ".join(problems))


def _check_post_run_clean(report: Report, root: Path) -> None:
    all_entries = list(root.rglob("*"))
    issues = []
    links = sorted(str(p.relative_to(root).as_posix()) for p in all_entries if p.is_symlink())
    if links:
        issues.append(f"symlinks created: {links[:5]}")
    caches = sorted({str(p.relative_to(root).as_posix()) for p in all_entries
                     if p.name in {"__pycache__", ".ipynb_checkpoints", ".cache"}})
    if caches:
        issues.append(f"caches created: {caches[:5]}")
    files = [p for p in all_entries if p.is_file() or p.is_symlink()]
    issues.extend(_manifest_problems(root, files))
    report.check("export remains unmodified and matches manifest.md after running exported code",
                 not issues, "; ".join(issues))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--validation-split", type=Path, required=True)
    ap.add_argument("--evaluated-predictions", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=EXPORT_PREDICTION_TOLERANCE)
    ap.add_argument("--mini-train", type=Path,
                    help="optional mini_train split to also smoke-verify exported model_training/train.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS)
    args = ap.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        fail_usage(f"--tolerance must be a finite non-negative float, got {args.tolerance}")
    report = Report("check_export")
    root = args.export_dir
    if not report.check("export directory exists", root.is_dir() and not root.is_symlink(), str(root)):
        return report.finish()
    missing_files = [r for r in REQUIRED_FILES if not (root / r).is_file()]
    missing_dirs = [r for r in REQUIRED_DIRS if not (root / r).is_dir()]
    empty_dirs = [r for r in REQUIRED_DIRS if (root / r).is_dir() and not any((root / r).rglob("*"))]
    layout_issues = []
    if missing_files:
        layout_issues.append(f"missing files: {missing_files}")
    if missing_dirs:
        layout_issues.append(f"missing directories: {missing_dirs}")
    if empty_dirs:
        layout_issues.append(f"empty directories: {empty_dirs}")
    report.check("export has the required layout", not layout_issues, "; ".join(layout_issues))
    all_entries = list(root.rglob("*"))
    links = sorted(str(p.relative_to(root).as_posix()) for p in all_entries if p.is_symlink())
    report.check("exported files are regular files", not links, f"symlinks: {links[:10]}")
    caches = sorted({str(p.relative_to(root).as_posix()) for p in all_entries
                     if p.name in {"__pycache__", ".ipynb_checkpoints", ".cache"}})
    report.check("export holds no caches", not caches, f"{caches[:10]}")
    files = [p for p in all_entries if p.is_file() or p.is_symlink()]
    _check_manifest(report, root, files)
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    labels = report.run("validation labels are valid", read_labels, args.validation_split / LABELS_FILE, NUMERIC_LABEL, True)
    if not report.ok or meta is None or labels is None:
        return report.finish()
    with tempfile.TemporaryDirectory(prefix="agentomics-export-") as tmp:
        output = Path(tmp) / "predictions.csv"
        try:
            result = run_inference(root / "model_inference/inference.py", args.validation_split / INPUT_DIR, output,
                                   root / "model_training/training_artifacts", args.python, args.timeout)
        except subprocess.TimeoutExpired:
            report.check("exported inference.py finishes within the timeout", False, f"{args.timeout}s")
            return report.finish()
        if not report.check("exported inference.py runs from a fresh working directory", result.returncode == 0,
                            (result.stderr or result.stdout)[-2000:]):
            return report.finish()
        fresh = check_predictions(report, output, set(labels[ID]), meta)
        if fresh is not None:
            _compare(report, fresh, args.evaluated_predictions, meta, args.tolerance)
    if args.mini_train is not None and report.ok:
        _check_exported_retrain(report, root / "model_training/train.py", args.mini_train, args.python, args.timeout)
    if report.ok:
        _check_post_run_clean(report, root)
    return report.finish()


def _check_exported_retrain(report: Report, train_script: Path, mini_train: Path, python: str, timeout: int) -> None:
    if not report.check("mini_train split exists for export retrain check", mini_train.is_dir(), str(mini_train)):
        return
    with tempfile.TemporaryDirectory(prefix="agentomics-export-retrain-") as tmp:
        cwd, artifacts = Path(tmp) / "cwd", Path(tmp) / "artifacts"
        cwd.mkdir()
        artifacts.mkdir()
        mini = str(mini_train.resolve())
        cmd = [python, str(train_script.resolve()), "--train-data", mini,
               "--validation-data", mini, "--artifacts-dir", str(artifacts)]
        try:
            res = subprocess.run(cmd, cwd=cwd, env=subprocess_env(), capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            report.check("exported train.py finishes on mini_train within the timeout", False, f"{timeout}s")
            return
        tail = (res.stderr or res.stdout)[-2000:]
        if not report.check("exported train.py retrains on mini_train from a fresh working directory",
                            res.returncode == 0, tail):
            return
        created = [p for p in artifacts.rglob("*") if p.is_file() or p.is_symlink()]
        report.check("exported train.py writes artifacts on mini_train", bool(created))


def _compare(report: Report, fresh: pd.DataFrame, evaluated_path: Path, meta: dict, tol: float) -> None:
    if not report.check("evaluated predictions file exists", evaluated_path.is_file(), str(evaluated_path)):
        return
    try:
        evaluated = pd.read_csv(evaluated_path, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as exc:
        report.check("evaluated predictions file parses as CSV", False, str(exc))
        return
    if not report.check("evaluated predictions have the same columns", list(evaluated.columns) == list(fresh.columns),
                        f"{list(evaluated.columns)} vs {list(fresh.columns)}"):
        return
    a = fresh.set_index(ID).sort_index()
    b = evaluated.set_index(ID).sort_index()
    if not report.check("same ids as the evaluated predictions", a.index.equals(b.index)):
        return
    av = a.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    bv = b.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not report.check("evaluated predictions contain finite numbers", bool(np.isfinite(bv).all())):
        return
    if meta["task_type"] == "classification":
        same = bool((a[PREDICTION].astype(float) == b[PREDICTION].astype(float)).all())
        report.check("same predicted classes", same)
        av, bv = av[:, 1:], bv[:, 1:]
    worst = float(np.abs(av - bv).max()) if av.size else 0.0
    report.check(f"values reproduce within {tol}", worst <= tol, f"largest difference {worst:.3g}")


if __name__ == "__main__":
    raise SystemExit(main())
