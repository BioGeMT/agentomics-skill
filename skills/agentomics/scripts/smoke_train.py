#!/usr/bin/env python3
"""Run train.py on mini_train into a disposable folder and optionally compare its artifacts.

Mirrors Agentomics' training validator: runs `python train.py --train-data MINI --validation-data
MINI --artifacts-dir TMP` from a fresh temporary working directory (with PYTHONDONTWRITEBYTECODE=1),
requires exit 0 and real (non-symlink) artifacts, and by default requires the submitted
training_artifacts/ to hold no files the current script does not create (leftovers from an earlier
attempt). Pass --smoke-only for a pre-training smoke check before full training runs.

  python smoke_train.py --train-script ATTEMPT/train.py --mini-train RUN/splits/split-0/mini_train [--smoke-only]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import SCRIPT_TIMEOUT_SECONDS, Report, subprocess_env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-script", type=Path, required=True)
    ap.add_argument("--mini-train", type=Path, required=True, help="mini_train split folder")
    ap.add_argument("--artifacts-dir", type=Path, help="submitted artifacts (default: training_artifacts/ next to train.py)")
    ap.add_argument("--smoke-only", action="store_true",
                    help="skip comparing against submitted training_artifacts/ (use before full training)")
    ap.add_argument("--python", default=sys.executable, help="interpreter of the run environment")
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS, help="seconds")
    args = ap.parse_args()
    report = Report("smoke_train")
    submitted = args.artifacts_dir or args.train_script.parent / "training_artifacts"
    if not report.check("train.py exists", args.train_script.is_file(), str(args.train_script)):
        return report.finish()
    with tempfile.TemporaryDirectory(prefix="agentomics-train-") as tmp:
        cwd, artifacts = Path(tmp) / "cwd", Path(tmp) / "artifacts"
        cwd.mkdir()
        artifacts.mkdir()
        mini = str(args.mini_train.resolve())
        cmd = [args.python, str(args.train_script.resolve()), "--train-data", mini,
               "--validation-data", mini, "--artifacts-dir", str(artifacts)]
        try:
            result = subprocess.run(cmd, cwd=cwd, env=subprocess_env(), capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            report.check("train.py finishes on mini_train within the timeout", False, f"{args.timeout}s")
            return report.finish()
        tail = (result.stderr or result.stdout)[-2000:]
        if not report.check("train.py exits 0 on mini_train from a fresh working directory", result.returncode == 0, tail):
            return report.finish()
        created = sorted(str(p.relative_to(artifacts)) for p in artifacts.rglob("*") if p.is_file() or p.is_symlink())
        report.check("train.py writes artifacts into --artifacts-dir", bool(created))
        links = [str(p.relative_to(artifacts)) for p in artifacts.rglob("*") if p.is_symlink()]
        report.check("written artifacts are real files, not symlinks", not links, f"{links[:10]}")
        if not args.smoke_only:
            if submitted.is_dir():
                existing = sorted(str(p.relative_to(submitted)) for p in submitted.rglob("*") if p.is_file() or p.is_symlink())
                leftovers = sorted(set(existing) - set(created))
                report.check("submitted training_artifacts/ has no leftover files", not leftovers,
                             f"not produced by the current train.py: {leftovers[:10]}")
                report.data = {"created": created, "not_in_submitted": sorted(set(created) - set(existing))}
            else:
                report.check("submitted training_artifacts/ exists", False, str(submitted))
        report.data.setdefault("created", created)
        report.data["stdout_tail"] = result.stdout[-500:]
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
