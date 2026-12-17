#!/usr/bin/env python3
"""Stage, verify and publish a new best-model export.

Copies train.py, training_artifacts/ and any sibling helper files needed by train.py (excluding
run metadata, logs and caches), inference.py (plus any sibling helpers when --infer-dir is given),
metrics.json, runtime_info/ and an exact SHA-256 manifest.md into a sibling staging folder, verifies
the metrics and staged export with check_export.py, and replaces --best-dir only when every check
passes (restoring the previous best/ if replacement fails).

  python export_best.py --train-dir ITER/train/attempt-1 \
      --infer-dir ITER/infer/attempt-1 \
      --metrics ITER/evaluate/attempt-1/metrics.json \
      --evaluated-predictions ITER/evaluate/attempt-1/eval_predictions_validation.csv \
      --validation-split RUN/splits/split-0/validation --dataset-dir RUN/dataset \
      --best-dir RUN/best --iteration 0 --split-id split-0 --metric AUROC
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _common import (EXPORT_PREDICTION_TOLERANCE, LABELS_FILE, METRIC_TOLERANCE,
                     SCRIPT_TIMEOUT_SECONDS, Report, fail_usage, higher_is_better,
                     is_finite_number, load_metadata, subprocess_env)
from compute_metrics import score

EXCLUDED_TRAIN_NAMES = {
    "assignment.md", "result.md", "train.log", "checks", "smoke_artifacts",
    "__pycache__", ".ipynb_checkpoints", ".cache", "wandb", "lightning_logs", "checkpoints_tmp",
}
EXCLUDED_INFER_NAMES = {
    "assignment.md", "result.md", "checks", "eval_predictions_dry_run.csv",
    "__pycache__", ".ipynb_checkpoints", ".cache", "wandb", "lightning_logs", "checkpoints_tmp",
}
EXCLUDED_CACHE_NAMES = {"__pycache__", ".ipynb_checkpoints", ".cache", "wandb", "lightning_logs", "checkpoints_tmp"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_regular_tree(src: Path, dst: Path, excluded_top: set[str] | None = None) -> list[str]:
    """Copy a directory tree excluding caches/excluded names; report any symlinks encountered."""
    symlinks: list[str] = []
    dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src.iterdir()):
        if entry.name in EXCLUDED_CACHE_NAMES or (excluded_top and entry.name in excluded_top):
            continue
        if entry.is_symlink():
            symlinks.append(str(entry))
            continue
        target = dst / entry.name
        if entry.is_dir():
            symlinks.extend(_copy_regular_tree(entry, target))
        elif entry.is_file():
            shutil.copy2(entry, target)
    return symlinks


def _write_runtime_info(runtime_dir: Path, python: str) -> None:
    runtime_dir.mkdir(parents=True, exist_ok=True)
    py_ver = subprocess.run([python, "--version"], capture_output=True, text=True)
    (runtime_dir / "python.txt").write_text((py_ver.stdout or py_ver.stderr).strip() + "\n", encoding="utf-8")
    plat = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_executable": python,
    }
    (runtime_dir / "platform.txt").write_text(json.dumps(plat, indent=2) + "\n", encoding="utf-8")
    freeze = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True)
    packages = freeze.stdout if freeze.returncode == 0 else f"# pip freeze unavailable (exit {freeze.returncode})\n"
    (runtime_dir / "packages.txt").write_text(packages, encoding="utf-8")


def _write_manifest(staged: Path, iteration: str, split_id: str, metric: str, direction: str,
                    metric_value, train_dir: Path, inference_script: Path, metrics_path: Path) -> None:
    lines = [
        "# Best model export manifest",
        "",
        f"- iteration: {iteration}",
        f"- split: {split_id}",
        f"- metric: {metric} ({direction}, validation/{metric} = {metric_value})",
        f"- train_dir: `{train_dir.resolve()}`",
        f"- inference_script: `{inference_script.resolve()}`",
        f"- metrics_source: `{metrics_path.resolve()}`",
        "",
        "## Exported file SHA-256 checksums",
        "",
    ]
    manifest_path = staged / "manifest.md"
    for path in sorted(p for p in staged.rglob("*") if p.is_file() and p != manifest_path):
        rel = path.relative_to(staged).as_posix()
        lines.append(f"- {rel}: {_sha256(path)}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _validate_best_dir_target(best_dir: Path, protected_inputs: list[Path]) -> None:
    if best_dir.is_symlink():
        fail_usage(f"--best-dir must not be a symlink: {best_dir}")
    if best_dir.exists() and not best_dir.is_dir():
        fail_usage(f"--best-dir exists and is not a directory: {best_dir}")
    for inp in protected_inputs:
        if _paths_overlap(best_dir, inp):
            fail_usage(f"--best-dir ({best_dir}) overlaps input path ({inp})")
    if best_dir.is_dir():
        entries = list(best_dir.iterdir())
        if entries:
            looks_like_export = (
                (best_dir / "manifest.md").is_file()
                and (best_dir / "model_training").is_dir()
                and (best_dir / "model_inference").is_dir()
            )
            if not looks_like_export:
                fail_usage(
                    f"--best-dir ({best_dir}) already exists and does not look like a previous Agentomics export "
                    f"(missing manifest.md, model_training/, or model_inference/); refusing to overwrite"
                )


def _is_unavailable(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("unavailable"), str) and bool(value["unavailable"].strip())


def _replace_directory_with_backup(staged: Path, best_dir: Path) -> None:
    """Replace best_dir with staged via sibling backup, restoring the previous best_dir on failure."""
    backup: Path | None = None
    if best_dir.exists():
        while True:
            candidate = best_dir.with_name(f".{best_dir.name}-previous-{os.getpid()}-{secrets.token_hex(4)}")
            if not candidate.exists() and not candidate.is_symlink():
                backup = candidate
                break
        best_dir.rename(backup)
    try:
        staged.rename(best_dir)
    except Exception:
        if backup is not None and backup.exists():
            backup.rename(best_dir)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", type=Path, required=True, help="accepted train attempt directory with train.py and training_artifacts/")
    infer_group = ap.add_mutually_exclusive_group(required=True)
    infer_group.add_argument("--infer-dir", type=Path, help="accepted infer attempt directory with inference.py and any sibling helpers")
    infer_group.add_argument("--inference-script", type=Path, help="accepted inference.py (single file, when no sibling helpers are needed)")
    ap.add_argument("--metrics", type=Path, required=True, help="metrics.json from the winning evaluation")
    ap.add_argument("--evaluated-predictions", type=Path, required=True, help="eval_predictions_validation.csv from evaluation")
    ap.add_argument("--validation-split", type=Path, required=True, help="validation split folder used for evaluation")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="prepared dataset directory")
    ap.add_argument("--best-dir", type=Path, required=True, help="destination best/ directory to publish into on success")
    ap.add_argument("--iteration", required=True, help="iteration number or id, e.g. 0")
    ap.add_argument("--split-id", required=True, help="split identity, e.g. split-0")
    ap.add_argument("--metric", required=True, help="primary metric name, e.g. AUROC or MAE")
    ap.add_argument("--mini-train", type=Path, help="optional mini_train split to also smoke-verify exported train.py")
    ap.add_argument("--tolerance", type=float, default=EXPORT_PREDICTION_TOLERANCE)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=SCRIPT_TIMEOUT_SECONDS)
    args = ap.parse_args()

    inference_script = args.infer_dir / "inference.py" if args.infer_dir else args.inference_script
    checks = [
        ("--train-dir", args.train_dir, True),
        ("--metrics", args.metrics, False),
        ("--evaluated-predictions", args.evaluated_predictions, False),
        ("--validation-split", args.validation_split, True),
        ("--dataset-dir", args.dataset_dir, True),
    ]
    if args.infer_dir:
        checks.append(("--infer-dir", args.infer_dir, True))
    else:
        checks.append(("--inference-script", args.inference_script, False))
    for label, path, is_dir in checks:
        if (is_dir and not path.is_dir()) or (not is_dir and not path.is_file()):
            fail_usage(f"{label} does not exist or has wrong type: {path}")

    protected_inputs = [
        args.train_dir,
        args.infer_dir if args.infer_dir else args.inference_script,
        args.metrics,
        args.evaluated_predictions,
        args.validation_split,
        args.dataset_dir,
    ]
    if args.mini_train:
        protected_inputs.append(args.mini_train)
    _validate_best_dir_target(args.best_dir, protected_inputs)

    report = Report("export_best")
    meta = report.run("dataset_metadata.json is valid", load_metadata, args.dataset_dir)
    if meta is None:
        return report.finish()
    try:
        direction = "higher is better" if higher_is_better(meta["task_type"], args.metric) else "lower is better"
    except ValueError as exc:
        report.check("metric is valid for the task", False, str(exc))
        return report.finish()
    try:
        metrics_data = json.loads(args.metrics.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        report.check("metrics.json is valid JSON", False, str(exc))
        return report.finish()
    if not report.check("metrics.json contains a JSON object", isinstance(metrics_data, dict)):
        return report.finish()
    primary_key = f"validation/{args.metric}"
    metric_value = metrics_data.get(primary_key)
    if not report.check(f"metrics.json contains a finite numeric {primary_key}",
                        is_finite_number(metric_value), f"got {metric_value!r}"):
        return report.finish()
    recomputed = report.run("validation metrics recomputed from evaluated predictions",
                            score, args.evaluated_predictions, args.validation_split / LABELS_FILE, meta)
    if recomputed is None:
        return report.finish()
    expected_val = {f"validation/{k}": v for k, v in recomputed.items()}
    claimed_val = {k: v for k, v in metrics_data.items() if k.startswith("validation/")}
    missing_keys = sorted(set(expected_val) - set(claimed_val))
    extra_keys = sorted(set(claimed_val) - set(expected_val))
    mismatches = []
    for key, actual in expected_val.items():
        if key not in claimed_val:
            continue
        claimed = claimed_val[key]
        if _is_unavailable(actual):
            if not _is_unavailable(claimed):
                mismatches.append(f"{key}: claimed {claimed}, recomputed {actual}")
        elif not is_finite_number(actual) or not is_finite_number(claimed) or abs(actual - claimed) > METRIC_TOLERANCE:
            mismatches.append(f"{key}: claimed {claimed}, recomputed {actual}")
    metrics_detail = "; ".join(
        part for part in [
            f"missing: {missing_keys}" if missing_keys else "",
            f"extra: {extra_keys}" if extra_keys else "",
            "; ".join(mismatches[:5]) if mismatches else "",
        ] if part
    )
    if not report.check("metrics.json matches recomputed validation metrics",
                        not missing_keys and not extra_keys and not mismatches, metrics_detail):
        return report.finish()

    if not report.check("train.py exists in --train-dir", (args.train_dir / "train.py").is_file()):
        return report.finish()
    if not report.check("training_artifacts/ exists in --train-dir",
                        (args.train_dir / "training_artifacts").is_dir()
                        and not (args.train_dir / "training_artifacts").is_symlink()):
        return report.finish()
    if not report.check("inference.py exists and is a regular file",
                        inference_script.is_file() and not inference_script.is_symlink(),
                        str(inference_script)):
        return report.finish()

    args.best_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".best-staging-", dir=args.best_dir.parent) as tmp:
        staged = Path(tmp) / "best-staging"
        staged.mkdir()
        symlinks = _copy_regular_tree(args.train_dir, staged / "model_training", excluded_top=EXCLUDED_TRAIN_NAMES)
        if not report.check("train directory contains no symlinks", not symlinks, f"symlinks: {symlinks[:5]}"):
            return report.finish()
        if args.infer_dir:
            infer_symlinks = _copy_regular_tree(args.infer_dir, staged / "model_inference", excluded_top=EXCLUDED_INFER_NAMES)
            if not report.check("infer directory contains no symlinks", not infer_symlinks, f"symlinks: {infer_symlinks[:5]}"):
                return report.finish()
        else:
            (staged / "model_inference").mkdir()
            shutil.copy2(inference_script, staged / "model_inference" / "inference.py")
        shutil.copy2(args.metrics, staged / "metrics.json")
        _write_runtime_info(staged / "runtime_info", args.python)
        _write_manifest(staged, str(args.iteration), args.split_id, args.metric, direction,
                        metric_value, args.train_dir, inference_script, args.metrics)

        check_script = Path(__file__).resolve().parent / "check_export.py"
        cmd = [
            args.python, str(check_script),
            "--export-dir", str(staged),
            "--validation-split", str(args.validation_split.resolve()),
            "--evaluated-predictions", str(args.evaluated_predictions.resolve()),
            "--dataset-dir", str(args.dataset_dir.resolve()),
            "--tolerance", str(args.tolerance),
            "--python", args.python,
            "--timeout", str(args.timeout),
        ]
        if args.mini_train:
            cmd.extend(["--mini-train", str(args.mini_train.resolve())])
        proc = subprocess.run(cmd, env=subprocess_env(), capture_output=True, text=True)
        check_export_report = None
        if proc.stdout.strip():
            try:
                check_export_report = json.loads(proc.stdout)
            except json.JSONDecodeError:
                check_export_report = None
        detail = "" if proc.returncode == 0 else (proc.stdout or proc.stderr)[-2000:]
        if not report.check("staged export passes check_export.py", proc.returncode == 0, detail):
            if check_export_report is not None:
                report.data["check_export"] = check_export_report
            return report.finish()
        _replace_directory_with_backup(staged, args.best_dir)
        report.data = {
            "best_dir": str(args.best_dir.resolve()),
            "manifest": str((args.best_dir / "manifest.md").resolve()),
            "metrics": str((args.best_dir / "metrics.json").resolve()),
        }
        if check_export_report is not None:
            report.data["check_export"] = check_export_report
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
