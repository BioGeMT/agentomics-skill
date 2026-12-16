#!/usr/bin/env python3
"""Check train/, validation/ and mini_train/ split folders against the prepared dataset.

Mirrors Agentomics' data-split validator: contract folders, matching input/ interface, disjoint
train/validation ids covering the full public dataset, mini_train inside train with min(100, n)
samples per class (classification) or min(100, n) samples (regression), unchanged sample files
linked rather than copied, and each split's input/ holding only its own samples.

  python check_split.py --split-dir RUN/splits/split-0 --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from _common import (ID, INPUT_DIR, LABELS_FILE, MINI_TRAIN, MINI_TRAIN_COUNT, NUMERIC_LABEL, TRAIN,
                     VALIDATION, Report, check_split_folder, class_ids, fail_usage,
                     is_valid_input_structure, load_metadata, parse_int_series, read_labels,
                     read_strict_csv)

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
    if not report.check("dataset metadata records a valid input_structure", is_valid_input_structure(structure),
                        f"expected non-empty list of strings, got {structure!r}"):
        return report.finish()

    extra = sorted(p.name for p in args.split_dir.iterdir() if p.name not in ALLOWED)
    report.check("split folder holds only train/, validation/, mini_train/ and manifest.md", not extra, f"unexpected: {extra}")
    labels = {}
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        path = args.split_dir / name
        report.check(f"{name}/ is a real directory, not a symlink", path.is_dir() and not path.is_symlink(),
                     f"{path} must be a real directory")
        report.check(f"{name}/input/ is a real directory, not a symlink",
                     (path / INPUT_DIR).is_dir() and not (path / INPUT_DIR).is_symlink(),
                     f"{path / INPUT_DIR} must be a real directory")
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

    supplied_validation = (args.dataset_dir / VALIDATION).is_dir()
    all_source_ids = _check_against_source(report, args.dataset_dir, labels, ids, supplied_validation)
    if all_source_ids is None:
        return report.finish()
    _check_mini_train(report, meta, labels)
    warnings = []
    if meta["task_type"] == "classification":
        _check_class_coverage(report, meta, labels, supplied_validation, warnings)
    unverified: dict[str, list[str]] = {}
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        missing_check = _check_input_files(report, name, args.split_dir / name, args.dataset_dir, ids[name], all_source_ids)
        if missing_check:
            unverified[name] = missing_check
    report.data = {"counts": {k: len(v) for k, v in ids.items()}}
    if warnings:
        report.data["warnings"] = warnings
    if unverified:
        report.data["unverified_inputs"] = unverified
    return report.finish()


def _check_against_source(report: Report, dataset_dir: Path, labels: dict, ids: dict,
                          supplied_validation: bool) -> set[str] | None:
    train_src = report.run("source train/labels.csv is valid", read_labels,
                           dataset_dir / TRAIN / LABELS_FILE, NUMERIC_LABEL, True)
    if train_src is None:
        return None
    source = {TRAIN: train_src}
    if supplied_validation:
        val_src = report.run("source validation/labels.csv is valid", read_labels,
                             dataset_dir / VALIDATION / LABELS_FILE, NUMERIC_LABEL, True)
        if val_src is None:
            return None
        source[VALIDATION] = val_src
        report.check("supplied validation split kept unchanged", ids[VALIDATION] == set(source[VALIDATION][ID]),
                     "the dataset supplies validation/: keep its ids unchanged in split/validation/")
        report.check("train split equals the supplied train", ids[TRAIN] == set(source[TRAIN][ID]))
    src = pd.concat(source.values()).set_index(ID)[NUMERIC_LABEL]
    all_source_ids = set(src.index)
    split_union = ids[TRAIN] | ids[VALIDATION]
    unknown = sorted(split_union - all_source_ids)
    report.check("split ids come only from the public dataset", not unknown, f"unknown ids: {unknown[:10]}")
    missing = sorted(all_source_ids - split_union)
    report.check("train and validation together cover all public dataset ids", not missing,
                 f"missing ids: {missing[:10]}")
    for name in (TRAIN, VALIDATION, MINI_TRAIN):
        df = labels[name].set_index(ID)[NUMERIC_LABEL]
        common = df.index.intersection(src.index)
        changed = [i for i in common if float(df[i]) != float(src[i])][:10]
        report.check(f"{name} labels match the source labels", not changed, f"changed ids: {changed}")
    return all_source_ids


def _check_class_coverage(report: Report, meta: dict, labels: dict, supplied_validation: bool, warnings: list[str]) -> None:
    allowed = set(class_ids(meta))
    train_vals = report.run("train labels are integer class ids", parse_int_series, labels[TRAIN][NUMERIC_LABEL], NUMERIC_LABEL)
    val_vals = report.run("validation labels are integer class ids", parse_int_series, labels[VALIDATION][NUMERIC_LABEL], NUMERIC_LABEL)
    if train_vals is not None:
        missing_train = sorted(allowed - set(train_vals.unique()))
        report.check("train contains every class", not missing_train, f"missing classes: {missing_train}")
    if val_vals is not None:
        missing_val = sorted(allowed - set(val_vals.unique()))
        if supplied_validation:
            if missing_val:
                warnings.append(f"supplied validation is missing classes {missing_val}; kept unchanged")
        else:
            report.check("validation contains every class", not missing_val, f"missing classes: {missing_val}")


def _check_mini_train(report: Report, meta: dict, labels: dict) -> None:
    train, mini = labels[TRAIN], labels[MINI_TRAIN]
    if meta["task_type"] == "regression":
        expected = min(MINI_TRAIN_COUNT, len(train))
        report.check("mini_train size is min(100, train size)", len(mini) == expected, f"expected {expected}, got {len(mini)}")
        return
    train_vals = report.run("mini_train check: train labels are integers", parse_int_series, train[NUMERIC_LABEL], NUMERIC_LABEL)
    mini_vals = report.run("mini_train check: mini_train labels are integers", parse_int_series, mini[NUMERIC_LABEL], NUMERIC_LABEL)
    if train_vals is None or mini_vals is None:
        return
    train_counts = train_vals.value_counts()
    mini_counts = mini_vals.value_counts()
    problems = []
    for label, available in sorted(train_counts.items()):
        expected = min(MINI_TRAIN_COUNT, available)
        if mini_counts.get(label, 0) != expected:
            problems.append(f"class {label}: expected {expected}, got {mini_counts.get(label, 0)}")
    report.check("mini_train has min(100, available) samples per class", not problems, "; ".join(problems[:10]))


def _extract_sample_id(path: Path, known_ids: set[str]) -> str | None:
    """Match a per-sample filename to a known sample ID, handling multi-part extensions and dotted IDs."""
    name = path.name
    if name in known_ids:
        return name
    cur = name
    while "." in cur:
        cur = cur.rsplit(".", 1)[0]
        if cur in known_ids:
            return cur
    return None


def _cells_match(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return False
    return math.isfinite(fa) and math.isfinite(fb) and math.isclose(fa, fb, rel_tol=1e-12, abs_tol=1e-12)


def _load_source_table(sources: list[Path], filename: str, sep: str) -> pd.DataFrame | None:
    """Read and concatenate source copies of a shared CSV/TSV if readable and carrying an id column."""
    frames = []
    for src in sources:
        candidate = src / filename
        if candidate.is_file():
            try:
                frame = read_strict_csv(candidate, sep=sep)
            except ValueError:
                return None
            if ID in frame.columns:
                frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _check_table_matches_source(split_df: pd.DataFrame, src_df: pd.DataFrame, entry_name: str,
                                split_ids: set[str]) -> str | None:
    if set(split_df.columns) != set(src_df.columns) or len(split_df.columns) != len(src_df.columns):
        return f"{entry_name}: columns {list(split_df.columns)} differ from source {list(src_df.columns)}"
    cols = list(src_df.columns)
    src_sub = src_df[src_df[ID].isin(split_ids)][cols]
    split_aligned = split_df[cols]

    split_counts = split_aligned[ID].value_counts()
    src_counts = src_sub[ID].value_counts()
    expected_counts = src_counts.reindex(split_counts.index)
    mismatched_counts = split_counts[split_counts != expected_counts].index.tolist()[:10]
    if mismatched_counts:
        return f"{entry_name}: row count per id differs from source (e.g. duplicate rows) for {mismatched_counts}"

    if not src_sub[ID].duplicated().any():
        s_idx = split_aligned.set_index(ID).sort_index()
        r_idx = src_sub.set_index(ID).sort_index()
        diff_mask = (s_idx != r_idx).any(axis=1)
        if not diff_mask.any():
            return None
        bad_ids = []
        for sid in s_idx.index[diff_mask]:
            if not all(_cells_match(a, b) for a, b in zip(s_idx.loc[sid], r_idx.loc[sid])):
                bad_ids.append(sid)
                if len(bad_ids) >= 5:
                    break
        if bad_ids:
            return f"{entry_name}: feature rows differ from source for ids {bad_ids}"
        return None

    # Multi-row-per-ID table: verify exact per-ID row multisets.
    src_rows = Counter(map(tuple, src_sub.itertuples(index=False, name=None)))
    split_rows = Counter(map(tuple, split_aligned.itertuples(index=False, name=None)))
    if src_rows != split_rows:
        return f"{entry_name}: multi-row records differ from source"
    return None


def _check_input_files(report: Report, name: str, split: Path, dataset_dir: Path,
                       split_ids: set[str], all_source_ids: set[str]) -> list[str]:
    inp = split / INPUT_DIR
    bad_links, copies, leaks, unverified = [], [], [], []
    sources = [dataset_dir / s / INPUT_DIR for s in (TRAIN, VALIDATION) if (dataset_dir / s / INPUT_DIR).is_dir()]
    for path in inp.rglob("*"):
        rel = path.relative_to(inp)
        if path.is_symlink():
            if not path.exists():
                bad_links.append(f"{rel} (broken symlink)")
                continue
            resolved = path.resolve()
            matches_source = any((src / rel).exists() and resolved == (src / rel).resolve() for src in sources)
            if not matches_source:
                bad_links.append(str(rel))
            continue
        if path.is_file():
            for src in sources:
                original = src / rel
                if original.is_file() and original.stat().st_size == path.stat().st_size and len(rel.parts) > 1:
                    copies.append(str(rel))
                    break
    for entry in sorted(inp.iterdir()):
        if entry.is_file() and entry.suffix.lower() in {".csv", ".tsv"}:
            sep = "\t" if entry.suffix.lower() == ".tsv" else ","
            try:
                split_df = read_strict_csv(entry, sep=sep)
            except ValueError as exc:
                leaks.append(f"{entry.name}: unreadable CSV/TSV ({exc})")
                continue
            if ID not in split_df.columns:
                unverified.append(f"{entry.name} (no '{ID}' column)")
                continue
            raw_ids = split_df[ID]
            table_ids = set(raw_ids)
            if table_ids != split_ids:
                leaks.append(f"{entry.name}: {len(table_ids - split_ids)} extra, {len(split_ids - table_ids)} missing ids")
                continue
            src_df = _load_source_table(sources, entry.name, sep)
            if src_df is not None:
                mismatch = _check_table_matches_source(split_df, src_df, entry.name, split_ids)
                if mismatch:
                    leaks.append(mismatch)
            elif raw_ids.duplicated().any():
                dups = raw_ids[raw_ids.duplicated()].drop_duplicates().head(10).tolist()
                leaks.append(f"{entry.name}: duplicate ids {dups}")
        elif entry.is_dir():
            children = list(entry.iterdir())
            matched = {}
            unmatched = []
            for child in children:
                sid = _extract_sample_id(child, all_source_ids)
                if sid is not None:
                    matched.setdefault(sid, []).append(child.name)
                else:
                    unmatched.append(child.name)
            if matched:
                found_ids = set(matched)
                if found_ids != split_ids:
                    leaks.append(f"{entry.name}/: {len(found_ids - split_ids)} extra, {len(split_ids - found_ids)} missing samples")
                if unmatched:
                    unverified.append(f"{entry.name}/ has {len(unmatched)} unmatched file(s) (e.g. {unmatched[:5]})")
            else:
                unverified.append(f"{entry.name}/ (filenames do not match dataset ids; verify membership separately)")
        else:
            unverified.append(f"{entry.name} (non-CSV/TSV format; verify membership separately)")
    report.check(f"{name}/input symlinks match their dataset source files", not bad_links, f"{bad_links[:10]}")
    report.check(f"{name}/input links unchanged sample files instead of copying", not copies, f"copies: {copies[:10]}")
    report.check(f"{name}/input holds exactly this split's samples", not leaks, "; ".join(leaks[:5]))
    return unverified


if __name__ == "__main__":
    raise SystemExit(main())
