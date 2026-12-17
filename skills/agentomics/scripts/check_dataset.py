#!/usr/bin/env python3
"""Check a dataset against the Agentomics folder contract.

Prepared (default): DATASET_DIR holds train/, optional validation/, dataset_metadata.json with
task_type, label_to_scalar (classification) and input_structure; labels are id,numeric_label.
Raw (--raw): an Agentomics source dataset with id,label labels, as users supply it.

  python check_dataset.py --dataset-dir RUN/dataset [--reserved RUN/reserved/test]
  python check_dataset.py --raw --dataset-dir datasets/my_data --task-type classification
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _common import (ID, INPUT_DIR, LABEL, LABELS_FILE, NUMERIC_LABEL, TASK_TYPES, TEST_PREFIX, TRAIN,
                     VALIDATION, Report, check_split_folder, class_ids, fail_usage, input_structure,
                     load_metadata, parse_int_series)

PREPARED_ENTRIES = {TRAIN, VALIDATION, "supplementary", "dataset_metadata.json", "dataset_description.md", "metadata.json"}
RAW_ENTRIES = {TRAIN, VALIDATION, "supplementary", "metadata.json", "dataset_description.md"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--raw", action="store_true", help="check a raw source dataset (id,label)")
    ap.add_argument("--task-type", choices=TASK_TYPES, help="raw mode: task type (default: metadata.json)")
    ap.add_argument("--reserved", type=Path, action="append", default=[],
                    help="prepared held-out split folder(s) to check; their features are not read")
    args = ap.parse_args()
    if not args.dataset_dir.is_dir():
        fail_usage(f"not a directory: {args.dataset_dir}")
    report = Report("check_dataset")
    (check_raw if args.raw else check_prepared)(args, report)
    return report.finish()


def _reserved_names(paths: list[Path]) -> dict[str, Path]:
    counts: dict[str, int] = {}
    for p in paths:
        counts[p.name] = counts.get(p.name, 0) + 1
    out: dict[str, Path] = {}
    for i, p in enumerate(paths):
        key = f"reserved:{p.name}" if counts[p.name] == 1 else f"reserved:{i}:{p.name}"
        out[key] = p
    return out


def check_prepared(args, report: Report) -> None:
    root = args.dataset_dir
    meta = report.run("dataset_metadata.json is valid", load_metadata, root)
    extra = sorted(p.name for p in root.iterdir() if p.name not in PREPARED_ENTRIES)
    report.check("only contract entries at the top level", not extra, f"unexpected: {extra}" if extra else "")
    if meta is None or not (root / TRAIN / INPUT_DIR).is_dir():
        report.check("train/input exists", (root / TRAIN / INPUT_DIR).is_dir())
        return
    structure = input_structure(root / TRAIN / INPUT_DIR)
    report.check("train/input is not empty", bool(structure), "train/input/ contains no files or directories")
    recorded = meta.get("input_structure")
    report.check("input_structure recorded and equal to train/input", recorded == structure,
                 f"recorded {recorded}, actual {structure}")
    paths = {TRAIN: root / TRAIN}
    if (root / VALIDATION).exists():
        paths[VALIDATION] = root / VALIDATION
    paths.update(_reserved_names(args.reserved))
    splits = {}
    warnings = []
    for name, path in paths.items():
        labels = report.run(f"{name} split follows the contract", check_split_folder, path, NUMERIC_LABEL, structure, True)
        if labels is not None:
            _check_numeric_labels(report, name, labels, meta, warnings)
            splits[name] = labels
    report.data = {"task_type": meta["task_type"], "input_structure": structure}
    if warnings:
        report.data["warnings"] = warnings
    _check_disjoint(report, splits)


def _check_numeric_labels(report: Report, name: str, labels: pd.DataFrame, meta: dict, warnings: list[str]) -> None:
    if meta["task_type"] != "classification":
        return
    values = report.run(f"{name} labels are integer class ids", parse_int_series, labels[NUMERIC_LABEL], NUMERIC_LABEL)
    if values is None:
        return
    allowed = set(class_ids(meta))
    present = set(values.unique())
    unknown = sorted(present - allowed)
    report.check(f"{name} labels are class ids from label_to_scalar", not unknown, f"unknown: {unknown[:10]}")
    if name == TRAIN:
        missing = sorted(allowed - present)
        report.check("train contains every class", not missing, f"missing classes: {missing}")
    elif name == VALIDATION:
        missing = sorted(allowed - present)
        if missing:
            warnings.append(f"supplied validation is missing classes {missing}; verify the primary metric is defined on it")


def _check_disjoint(report: Report, splits: dict) -> None:
    frames = {k: v for k, v in splits.items() if isinstance(v, pd.DataFrame)}
    names = sorted(frames)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sorted(set(frames[a][ID]) & set(frames[b][ID]))
            report.check(f"{a} and {b} ids are disjoint", not overlap, f"shared ids: {overlap[:10]}")


def _label_values(path: Path) -> set[str] | None:
    """Non-empty label values of a labels.csv, read leniently; None when unreadable."""
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return None
    if LABEL not in frame.columns:
        return None
    return {v for v in frame[LABEL].str.strip() if v}


def check_raw(args, report: Report) -> None:
    root = args.dataset_dir
    task_type = args.task_type
    if task_type is None and (root / "metadata.json").is_file():
        try:
            raw_meta = json.loads((root / "metadata.json").read_text())
            if isinstance(raw_meta, dict):
                task_type = raw_meta.get("task_type")
        except (json.JSONDecodeError, OSError):
            task_type = None
    report.check("task type known", task_type in TASK_TYPES, "pass --task-type or add metadata.json with task_type")
    extra = sorted(p.name for p in root.iterdir()
                   if p.name not in RAW_ENTRIES and not (p.is_dir() and p.name.startswith(TEST_PREFIX)))
    report.check("only contract entries at the top level", not extra, f"unexpected: {extra}" if extra else "")
    if not (root / TRAIN / INPUT_DIR).is_dir() or not (root / TRAIN / LABELS_FILE).is_file():
        report.check("train/input and train/labels.csv exist", False)
        return
    structure = input_structure(root / TRAIN / INPUT_DIR)
    report.check("train/input is not empty", bool(structure), "train/input/ contains no files or directories")
    numeric = task_type == "regression"
    names = [TRAIN, VALIDATION] + sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith(TEST_PREFIX))
    splits = {}
    for name in names:
        if (root / name).exists():
            labels = report.run(f"{name} split follows the contract", check_split_folder, root / name, LABEL, structure, numeric)
            if labels is not None:
                splits[name] = labels
    if task_type == "classification":
        # Compare classes even when a split failed its contract, so every problem shows in one run.
        classes = {name: _label_values(root / name / LABELS_FILE) for name in names if (root / name).exists()}
        train_classes = classes.get(TRAIN) or set()
        report.check("train has at least two classes", len(train_classes) >= 2, f"classes: {sorted(train_classes)[:10]}")
        for name, values in classes.items():
            unseen = sorted((values or set()) - train_classes)
            if name != TRAIN:
                report.check(f"{name} labels all occur in train", not unseen, f"unseen: {unseen[:10]}")
    report.data = {"task_type": task_type, "input_structure": structure,
                   "rows": {k: len(v) for k, v in splits.items()}}
    _check_disjoint(report, {k: v for k, v in splits.items() if k in (TRAIN, VALIDATION)})


if __name__ == "__main__":
    raise SystemExit(main())
