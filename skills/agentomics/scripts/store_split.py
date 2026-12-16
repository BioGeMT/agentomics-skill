#!/usr/bin/env python3
"""Store an accepted split into splits/split-N/ with absolute symlinks and manifest.md.

Copies a validated split folder (train/, validation/, mini_train/) into a fresh destination
directory, preserving per-sample symlinks and rewriting any relative symlinks to absolute targets
so moving or copying never breaks links or dereferences them into copies. Writes manifest.md with
labels.csv SHA-256 checksums and sample counts, then validates the stored copy with check_split.py
before publishing it to --dest-split.

  python store_split.py --source-split ITER/split/attempt-1/split \
      --dest-split RUN/splits/split-0 --dataset-dir RUN/dataset
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from _common import LABELS_FILE, MINI_TRAIN, TRAIN, VALIDATION, Report, fail_usage, subprocess_env

SPLIT_SUBDIRS = (TRAIN, VALIDATION, MINI_TRAIN)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_with_absolute_symlinks(src_dir: Path, dst_dir: Path) -> None:
    """Copy a directory tree, rewriting every symlink to its resolved absolute target."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src_dir.iterdir()):
        dst = dst_dir / entry.name
        if entry.is_symlink():
            target = entry.resolve()
            os.symlink(target, dst)
        elif entry.is_dir():
            _copy_with_absolute_symlinks(entry, dst)
        else:
            shutil.copy2(entry, dst)


def _write_split_manifest(split_dir: Path, source_split: Path) -> None:
    lines = [
        "# Split manifest",
        "",
        f"- source: `{source_split.resolve()}`",
        "",
        "## Membership checksums",
        "",
    ]
    for name in SPLIT_SUBDIRS:
        labels_path = split_dir / name / LABELS_FILE
        rows = len(pd.read_csv(labels_path, dtype=str, keep_default_na=False))
        lines.append(f"- {name}/{LABELS_FILE}: {_sha256(labels_path)} ({rows} rows)")
    (split_dir / "manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-split", type=Path, required=True, help="accepted attempt split folder holding train/, validation/, mini_train/")
    ap.add_argument("--dest-split", type=Path, required=True, help="destination folder (must not already exist), e.g. RUN/splits/split-0")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="prepared dataset directory")
    ap.add_argument("--python", default=sys.executable, help="interpreter for running check_split.py")
    args = ap.parse_args()
    if not args.source_split.is_dir():
        fail_usage(f"source split is not a directory: {args.source_split}")
    if not args.dataset_dir.is_dir():
        fail_usage(f"dataset dir is not a directory: {args.dataset_dir}")
    if args.dest_split.exists() or args.dest_split.is_symlink():
        fail_usage(f"destination split already exists (choose a new split-N path): {args.dest_split}")

    report = Report("store_split")
    missing = [name for name in SPLIT_SUBDIRS if not (args.source_split / name).is_dir()]
    if not report.check("source split contains train/, validation/, mini_train/", not missing, f"missing: {missing}"):
        return report.finish()

    args.dest_split.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".split-staging-", dir=args.dest_split.parent) as tmp:
        staged = Path(tmp) / args.dest_split.name
        staged.mkdir()
        for name in SPLIT_SUBDIRS:
            _copy_with_absolute_symlinks(args.source_split / name, staged / name)

        check_script = Path(__file__).resolve().parent / "check_split.py"
        proc = subprocess.run(
            [args.python, str(check_script), "--split-dir", str(staged), "--dataset-dir", str(args.dataset_dir.resolve())],
            env=subprocess_env(), capture_output=True, text=True,
        )
        detail = ""
        if proc.returncode != 0:
            detail = (proc.stdout or proc.stderr)[-2000:]
        if not report.check("stored split passes check_split.py", proc.returncode == 0, detail):
            return report.finish()
        _write_split_manifest(staged, args.source_split)
        shutil.move(str(staged), str(args.dest_split))
        report.data = {
            "dest_split": str(args.dest_split.resolve()),
            "manifest": str((args.dest_split / "manifest.md").resolve()),
        }
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
