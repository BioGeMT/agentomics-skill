#!/usr/bin/env python3
"""Check train/, validation/ and mini_train/ split folders against the prepared dataset.

Mirrors Agentomics' data-split validator: contract folders, matching input/ interface, disjoint
train/validation ids, mini_train inside train with min(100, n) samples per class (classification)
or min(100, n) samples (regression), unchanged sample files linked rather than copied, and each
split's input/ holding only its own samples.

  python check_split.py --split-dir RUN/splits/split-0 --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _common import (ID, INPUT_DIR, LABELS_FILE, MINI_TRAIN, MINI_TRAIN_COUNT, NUMERIC_LABEL, TRAIN,
                     VALIDATION, Report, check_split_folder, class_ids, fail_usage, load_metadata, read_labels)

ALLOWED = {TRAIN, VALIDATION, MINI_TRAIN, "manifest.md"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", type=Path, required=True, help="folder holding train/, validation/, mini_train/")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="prepared dataset with dataset_metadata.json")
    args = ap.parse_args()
    for d in (args.split_dir, args.dataset_dir):
        if not d.is_dir():
            fail_usage(f"not a directory: {d}")
    report = Report("check_split")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    if meta is None:
        return report.finish()
    structure = meta.get("input_structure")
    report.check("dataset metadata records input_structure", bool(structure))

    extra = sorted(p.name for p in args.split_dir.iterdir() if p.name not in ALLOWED)
    report.check("split folder holds only train/, validation/, mini_train/ and manifest.md", not extra, f"unexpected: {extra}")
    labels = {}
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        path = args.split_dir / name
        df = report.run(f"{name} follows the contract", check_split_folder, path, NUMERIC_LABEL, structure, True)
        if df is not None:
            labels[name] = df
            report.check(f"{name}/labels.csv is a regular file", not (path / LABELS_FILE).is_symlink(),
                         "write a new labels.csv for each split")
    if len(labels) < 3:
        return report.finish()
    ids = {k: set(v[ID]) for k, v in labels.items()}

    overlap = sorted(ids[TRAIN] & ids[VALIDATION])
    report.check("train and validation ids are disjoint", not overlap, f"shared: {overlap[:10]}")
    outside = sorted(ids[MINI_TRAIN] - ids[TRAIN])
    report.check("mini_train ids are a subset of train", not outside, f"not in train: {outside[:10]}")

    _check_against_source(report, args.dataset_dir, labels, ids)
    _check_mini_train(report, meta, labels)
    if meta["task_type"] == "classification":
        missing = sorted(set(class_ids(meta)) - set(pd.to_numeric(labels[VALIDATION][NUMERIC_LABEL])))
        report.check("validation contains every class", not missing, f"missing classes: {missing}")
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        _check_input_files(report, name, args.split_dir / name, args.dataset_dir, ids[name])
    report.data = {"counts": {k: len(v) for k, v in ids.items()}}
    return report.finish()


def _check_against_source(report: Report, dataset_dir: Path, labels: dict, ids: dict) -> None:
    source = {TRAIN: read_labels(dataset_dir / TRAIN / LABELS_FILE, NUMERIC_LABEL, numeric=True)}
    if (dataset_dir / VALIDATION).is_dir():
        source[VALIDATION] = read_labels(dataset_dir / VALIDATION / LABELS_FILE, NUMERIC_LABEL, numeric=True)
        report.check("supplied validation split kept unchanged", ids[VALIDATION] == set(source[VALIDATION][ID]),
                     "the dataset supplies validation/: keep it and create only mini_train/")
        report.check("train split equals the supplied train", ids[TRAIN] == set(source[TRAIN][ID]))
    src = pd.concat(source.values()).set_index(ID)[NUMERIC_LABEL]
    unknown = sorted((ids[TRAIN] | ids[VALIDATION]) - set(src.index))
    report.check("split ids come only from the public dataset", not unknown, f"unknown ids: {unknown[:10]}")
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        df = labels[name].set_index(ID)[NUMERIC_LABEL]
        common = df.index.intersection(src.index)
        changed = [i for i in common if float(df[i]) != float(src[i])][:10]
        report.check(f"{name} labels match the source labels", not changed, f"changed ids: {changed}")


def _check_mini_train(report: Report, meta: dict, labels: dict) -> None:
    train, mini = labels[TRAIN], labels[MINI_TRAIN]
    if meta["task_type"] == "regression":
        expected = min(MINI_TRAIN_COUNT, len(train))
        report.check("mini_train size is min(100, train size)", len(mini) == expected, f"expected {expected}, got {len(mini)}")
        return
    train_counts = train[NUMERIC_LABEL].value_counts()
    mini_counts = mini[NUMERIC_LABEL].value_counts()
    problems = []
    for label, available in train_counts.items():
        expected = min(MINI_TRAIN_COUNT, available)
        if mini_counts.get(label, 0) != expected:
            problems.append(f"class {label}: expected {expected}, got {mini_counts.get(label, 0)}")
    report.check("mini_train has min(100, available) samples per class", not problems, "; ".join(problems[:10]))


def _check_input_files(report: Report, name: str, split: Path, dataset_dir: Path, split_ids: set) -> None:
    inp = split / INPUT_DIR
    dataset_root = dataset_dir.resolve()
    escaping, copies, leaks = [], [], []
    sources = [dataset_dir / s / INPUT_DIR for s in (TRAIN, VALIDATION) if (dataset_dir / s / INPUT_DIR).is_dir()]
    for path in inp.rglob("*"):
        rel = path.relative_to(inp)
        if path.is_symlink():
            if not path.resolve().is_relative_to(dataset_root):
                escaping.append(str(rel))
            continue
        if path.is_file():
            for src in sources:
                original = src / rel
                if original.is_file() and original.stat().st_size == path.stat().st_size and len(rel.parts) > 1:
                    copies.append(str(rel))
                    break
    for table in [p for p in inp.iterdir() if p.suffix.lower() in {".csv", ".tsv"} and p.is_file()]:
        sep = "\t" if table.suffix.lower() == ".tsv" else ","
        cols = pd.read_csv(table, sep=sep, nrows=0).columns
        if ID in cols:
            table_ids = set(pd.read_csv(table, sep=sep, usecols=[ID], dtype=str, keep_default_na=False)[ID])
            if table_ids != split_ids:
                leaks.append(f"{table.name}: {len(table_ids - split_ids)} extra, {len(split_ids - table_ids)} missing ids")
    for sub in [p for p in inp.iterdir() if p.is_dir()]:
        stems = {p.stem for p in sub.iterdir()}
        if stems & split_ids and stems != split_ids:
            leaks.append(f"{sub.name}/: {len(stems - split_ids)} extra, {len(split_ids - stems)} missing samples")
    report.check(f"{name}/input symlinks stay inside the dataset", not escaping, f"{escaping[:10]}")
    report.check(f"{name}/input links unchanged sample files instead of copying", not copies, f"copies: {copies[:10]}")
    report.check(f"{name}/input holds exactly this split's samples", not leaks, "; ".join(leaks[:5]))


if __name__ == "__main__":
    raise SystemExit(main())
