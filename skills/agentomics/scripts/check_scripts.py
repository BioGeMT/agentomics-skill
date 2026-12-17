#!/usr/bin/env python3
"""Static checks on generated train.py / inference.py, before running them.

Mirrors Agentomics' training and inference validators: fixed file names, regular files (not
symlinks), training_artifacts/ next to train.py as a real directory with no symlinks or caches,
the exact command-line flags, and no references to other iterations, attempts, versioned splits,
reserved/ test data, supplementary/ or (for inference) labels.csv. Pass --run-root to also reject
absolute paths into the run workspace.

  python check_scripts.py --train-script ATTEMPT/train.py --inference-script ATTEMPT/inference.py --run-root RUN
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import Report, fail_usage, forbidden_references

TRAIN_FLAGS = ("--train-data", "--validation-data", "--artifacts-dir")
INFERENCE_FLAGS = ("--input", "--output", "--artifacts-dir")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-script", type=Path)
    ap.add_argument("--inference-script", type=Path)
    ap.add_argument("--run-root", type=Path, help="run workspace; absolute paths into it are rejected")
    args = ap.parse_args()
    if not args.train_script and not args.inference_script:
        fail_usage("pass --train-script and/or --inference-script")
    report = Report("check_scripts")
    run_root = str(args.run_root.resolve()) if args.run_root else None
    if args.train_script:
        _check_script(report, args.train_script, "train.py", TRAIN_FLAGS, run_root, [])
        _check_artifacts(report, args.train_script)
    if args.inference_script:
        _check_script(report, args.inference_script, "inference.py", INFERENCE_FLAGS, run_root,
                      [(r"labels\.csv", "labels.csv (inference must not read labels)")])
    return report.finish()


def _check_script(report: Report, path: Path, name: str, flags, run_root, extra) -> None:
    exists = report.check(f"{name} exists", path.is_file(), str(path))
    if not exists:
        return
    report.check(f"{name} has the required name", path.name == name, f"found {path.name}")
    report.check(f"{name} is a regular file, not a symlink", not path.is_symlink())
    text = path.read_text(errors="replace")
    missing = [f for f in flags if f not in text]
    report.check(f"{name} accepts {' '.join(flags)}", not missing, f"missing flags: {missing}")
    found = forbidden_references(text, extra)
    report.check(f"{name} references nothing outside its own folder", not found, "; ".join(found))
    if run_root:
        report.check(f"{name} has no absolute paths into the run workspace", run_root not in text,
                     f"contains {run_root}")


def _check_artifacts(report: Report, train_script: Path) -> None:
    artifacts = train_script.parent / "training_artifacts"
    if not report.check("training_artifacts/ exists next to train.py", artifacts.is_dir(), str(artifacts)):
        return
    report.check("training_artifacts/ is a real directory, not a symlink", not artifacts.is_symlink())
    files = [p for p in artifacts.rglob("*") if p.is_file() or p.is_symlink()]
    report.check("training_artifacts/ is not empty", bool(files))
    links = [str(p.relative_to(artifacts)) for p in artifacts.rglob("*") if p.is_symlink()]
    report.check("training_artifacts/ contains no symlinks", not links, f"{links[:10]}")
    caches = [str(p.relative_to(artifacts)) for p in artifacts.rglob("*")
              if p.name in {"__pycache__", ".cache", "wandb", "lightning_logs", "checkpoints_tmp"}]
    report.check("training_artifacts/ contains no caches", not caches, f"{caches[:10]}")


if __name__ == "__main__":
    raise SystemExit(main())
