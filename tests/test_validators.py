"""Each validator passes a correct synthetic run and fails the specific rule it guards."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import SCRIPTS, failed, run, write_manifest, write_split


def paths(r):
    s = r / "splits" / "split-0"
    it = r / "iterations" / "iteration-0"
    ev = it / "evaluate" / "attempt-1"
    return {
        "dataset": r / "dataset",
        "split": s,
        "train_py": it / "train" / "train.py",
        "infer_py": it / "infer" / "inference.py",
        "artifacts": it / "train" / "training_artifacts",
        "eval_dir": ev,
        "preds": ev / "eval_predictions_validation.csv",
        "metrics": ev / "metrics.json",
        "best": r / "best-staging",
    }


def test_full_run_passes_every_validator(run_dir, tmp_path):
    p = paths(run_dir)
    m = tmp_path / "metrics.json"
    eval_out = tmp_path / "eval_check"
    calls = [
        ("check_dataset.py", "--dataset-dir", p["dataset"], "--reserved", run_dir / "reserved" / "test"),
        ("check_dataset.py", "--dataset-dir", p["dataset"]),
        ("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"]),
        ("check_scripts.py", "--train-script", p["train_py"], "--inference-script", p["infer_py"], "--run-root", run_dir),
        ("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train", "--smoke-only"),
        ("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train"),
        ("check_inference.py", "--inference-script", p["infer_py"], "--artifacts-dir", p["artifacts"],
         "--split-dir", p["split"] / "mini_train", "--dataset-dir", p["dataset"]),
        ("check_predictions.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
         "--dataset-dir", p["dataset"]),
        ("evaluate.py", "--inference-script", p["infer_py"], "--artifacts-dir", p["artifacts"],
         "--split-dir", p["split"], "--dataset-dir", p["dataset"], "--output-dir", eval_out),
        ("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
         "--dataset-dir", p["dataset"], "--output", m),
        ("compare_best.py", "--metric", "AUROC", "--dataset-dir", p["dataset"],
         "--candidate", p["metrics"], "--candidate-split", "split-0",
         "--best", p["best"] / "metrics.json", "--best-split", "split-0"),
        ("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
         "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"]),
    ]
    for call in calls:
        code, report = run(*call)
        assert code == 0, (call[0], failed(report) or report)
    metrics = json.loads(m.read_text())
    assert set(metrics) == {f"validation/{k}" for k in ["ACC", "AUPRC", "AUROC", "F1", "LOG_LOSS", "MCC"]}
    assert metrics["validation/AUROC"] > 0.8
    assert (eval_out / "eval_predictions_validation.csv").is_file()
    assert (eval_out / "eval_predictions_train.csv").is_file()
    eval_metrics = json.loads((eval_out / "metrics.json").read_text())
    assert "validation/AUROC" in eval_metrics and "train/AUROC" in eval_metrics
    code, report = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"], "--expect", m)
    assert code == 0


def test_split_rejects_overlap_missing_coverage_and_wrong_mini_train(run_dir):
    p = paths(run_dir)
    val = p["split"] / "validation"
    labels = pd.read_csv(val / "labels.csv", dtype=str)
    train_labels = pd.read_csv(p["split"] / "train" / "labels.csv", dtype=str)
    labels.iloc[0] = train_labels.iloc[0]
    labels.to_csv(val / "labels.csv", index=False)
    mini = p["split"] / "mini_train" / "labels.csv"
    pd.read_csv(mini, dtype=str).head(150).to_csv(mini, index=False)
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1
    bad = failed(report)
    assert "train and validation ids are disjoint" in bad
    assert "train and validation together cover all public dataset ids" in bad
    assert "mini_train has min(100, available) samples per class" in bad
    assert "validation/input holds exactly this split's samples" in bad


def test_split_rejects_missing_class_in_train_and_handles_supplied_validation_without_deadlock(tmp_path):
    # Case 1: train missing class 1 (all class 1 put in validation) must fail.
    ds = tmp_path / "ds1"
    df = pd.DataFrame({
        "id": [f"s{i}" for i in range(6)],
        "f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "f2": [1.0] * 6,
        "numeric_label": [0, 0, 0, 0, 1, 1],
    })
    write_split(ds / "train", df)
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"a": 0, "b": 1},
        "numeric_label_col": "numeric_label", "input_structure": ["data.csv"]}))
    sp = tmp_path / "sp1"
    write_split(sp / "train", df.iloc[:4])
    write_split(sp / "validation", df.iloc[4:])
    write_split(sp / "mini_train", df.iloc[:4])
    code, report = run("check_split.py", "--split-dir", sp, "--dataset-dir", ds)
    assert code == 1
    assert "train contains every class" in failed(report)

    # Case 2: supplied validation missing a rare class must not deadlock check_split.py.
    ds2 = tmp_path / "ds2"
    train_df = pd.DataFrame({
        "id": [f"t{i}" for i in range(6)], "f1": range(6), "f2": range(6),
        "numeric_label": [0, 0, 1, 1, 2, 2],
    })
    val_df = pd.DataFrame({
        "id": ["v0", "v1"], "f1": [10, 11], "f2": [10, 11], "numeric_label": [0, 1],
    })
    write_split(ds2 / "train", train_df)
    write_split(ds2 / "validation", val_df)
    (ds2 / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"c0": 0, "c1": 1, "c2": 2},
        "numeric_label_col": "numeric_label", "input_structure": ["data.csv"]}))
    sp2 = tmp_path / "sp2"
    write_split(sp2 / "train", train_df)
    write_split(sp2 / "validation", val_df)
    write_split(sp2 / "mini_train", train_df)
    code, report = run("check_split.py", "--split-dir", sp2, "--dataset-dir", ds2)
    assert code == 0, report
    assert report["data"]["warnings"]


def test_split_symlinks_multipart_suffixes_duplicate_csv_and_unverified(tmp_path):
    # Dataset whose train/input/reads/ contains symlinked source files with multipart suffixes (.fastq.gz).
    raw_reads = tmp_path / "raw_reads"
    raw_reads.mkdir()
    ids = ["s0", "s1", "s2", "s3", "s.4", "s.5"]
    for sid in ids:
        (raw_reads / f"{sid}.fastq.gz").write_text(f"@{sid}\nACGT\n")

    ds = tmp_path / "ds"
    (ds / "train" / "input" / "reads").mkdir(parents=True)
    for sid in ids:
        os.symlink((raw_reads / f"{sid}.fastq.gz").resolve(), ds / "train" / "input" / "reads" / f"{sid}.fastq.gz")
    pd.DataFrame({"id": ids, "numeric_label": [0, 1, 0, 1, 0, 1]}).to_csv(ds / "train" / "labels.csv", index=False)
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"neg": 0, "pos": 1},
        "numeric_label_col": "numeric_label", "input_structure": ["reads/"]}))

    sp = tmp_path / "sp"
    split_map = {"train": ids[:4], "validation": ids[4:], "mini_train": ids[:4]}
    for name, sids in split_map.items():
        (sp / name / "input" / "reads").mkdir(parents=True)
        for sid in sids:
            os.symlink((ds / "train" / "input" / "reads" / f"{sid}.fastq.gz").resolve(),
                       sp / name / "input" / "reads" / f"{sid}.fastq.gz")
        pd.DataFrame({"id": sids, "numeric_label": [0, 1, 0, 1][:len(sids)]}).to_csv(sp / name / "labels.csv", index=False)

    # Valid symlinks to dataset-owned targets (even when dataset itself symlinks raw files) pass.
    code, report = run("check_split.py", "--split-dir", sp, "--dataset-dir", ds)
    assert code == 0, report

    # Cross-sample mis-link (s.4 pointing to s0's file) must fail!
    bad_link = sp / "validation" / "input" / "reads" / "s.4.fastq.gz"
    bad_link.unlink()
    os.symlink((ds / "train" / "input" / "reads" / "s0.fastq.gz").resolve(), bad_link)
    code, report = run("check_split.py", "--split-dir", sp, "--dataset-dir", ds)
    assert code == 1 and "validation/input symlinks match their dataset source files" in failed(report)

    # Restore s.4 and leak a train .fastq.gz into validation: multipart suffix must be caught!
    bad_link.unlink()
    os.symlink((ds / "train" / "input" / "reads" / "s.4.fastq.gz").resolve(), bad_link)
    os.symlink((ds / "train" / "input" / "reads" / "s0.fastq.gz").resolve(),
               sp / "validation" / "input" / "reads" / "s0.fastq.gz")
    code, report = run("check_split.py", "--split-dir", sp, "--dataset-dir", ds)
    assert code == 1 and "validation/input holds exactly this split's samples" in failed(report)


def test_split_detects_duplicate_csv_rows_and_reports_unverified_format(run_dir, tmp_path):
    p = paths(run_dir)
    val_csv = p["split"] / "validation" / "input" / "data.csv"
    df = pd.read_csv(val_csv, dtype=str)
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(val_csv, index=False)
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1 and "validation/input holds exactly this split's samples" in failed(report)

    # Non-CSV format (e.g. .fasta) must be reported in unverified_inputs rather than passing silently.
    ds = tmp_path / "fasta_ds"
    (ds / "train" / "input").mkdir(parents=True)
    (ds / "train" / "input" / "seqs.fasta").write_text(">s0\nACGT\n>s1\nTGCA\n>s2\nAAAA\n>s3\nCCCC\n")
    pd.DataFrame({"id": ["s0", "s1", "s2", "s3"], "numeric_label": [0, 1, 0, 1]}).to_csv(
        ds / "train" / "labels.csv", index=False)
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"a": 0, "b": 1},
        "numeric_label_col": "numeric_label", "input_structure": ["seqs.fasta"]}))
    sp = tmp_path / "fasta_sp"
    for name, sids in {"train": ["s0", "s1"], "validation": ["s2", "s3"], "mini_train": ["s0", "s1"]}.items():
        (sp / name / "input").mkdir(parents=True)
        (sp / name / "input" / "seqs.fasta").write_text("\n".join(f">{s}\nACGT" for s in sids) + "\n")
        pd.DataFrame({"id": sids, "numeric_label": [0, 1]}).to_csv(sp / name / "labels.csv", index=False)
    code, report = run("check_split.py", "--split-dir", sp, "--dataset-dir", ds)
    assert code == 0, report
    assert "unverified_inputs" in report["data"] and "validation" in report["data"]["unverified_inputs"]


def test_split_rejects_interface_change(run_dir):
    p = paths(run_dir)
    (p["split"] / "validation" / "input" / "extra.csv").write_text("id\n")
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1 and "validation follows the contract" in failed(report)


def test_dataset_rejects_empty_input_and_bad_metadata_and_handles_duplicate_reserved_names(tmp_path):
    ds = tmp_path / "empty_ds"
    (ds / "train" / "input").mkdir(parents=True)
    pd.DataFrame({"id": ["a", "b"], "numeric_label": [0, 1]}).to_csv(ds / "train" / "labels.csv", index=False)
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"neg": 0, "pos": 1},
        "numeric_label_col": "numeric_label", "input_structure": []}))
    code, report = run("check_dataset.py", "--dataset-dir", ds)
    assert code == 1 and "train/input is not empty" in failed(report)

    # Non-integer class map values rejected.
    (ds / "train" / "input" / "data.csv").write_text("id,x\na,1\nb,2\n")
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"neg": 0.5, "pos": 1.5},
        "numeric_label_col": "numeric_label", "input_structure": ["data.csv"]}))
    code, report = run("check_dataset.py", "--dataset-dir", ds)
    assert code == 1 and "dataset_metadata.json is valid" in failed(report)

    # Agentomics metadata.json with task_metadata.label_to_scalar accepted.
    (ds / "dataset_metadata.json").unlink()
    (ds / "metadata.json").write_text(json.dumps({
        "task_type": "classification",
        "task_metadata": {"label_to_scalar": {"neg": 0, "pos": 1}},
        "numeric_label_col": "numeric_label",
        "input_structure": ["data.csv"],
    }))
    r1 = tmp_path / "cohort_a" / "test"
    r2 = tmp_path / "cohort_b" / "test"
    for r, rid in [(r1, "r1"), (r2, "r2")]:
        (r / "input").mkdir(parents=True)
        pd.DataFrame({"id": [rid], "x": [1]}).to_csv(r / "input" / "data.csv", index=False)
        pd.DataFrame({"id": [rid], "numeric_label": [0]}).to_csv(r / "labels.csv", index=False)
    # Break r1 (overlap with train) while r2 is clean; repeated basename must still check r1!
    pd.DataFrame({"id": ["a"], "numeric_label": [0]}).to_csv(r1 / "labels.csv", index=False)
    code, report = run("check_dataset.py", "--dataset-dir", ds, "--reserved", r1, "--reserved", r2)
    assert code == 1 and any("ids are disjoint" in c for c in failed(report))


def test_dataset_rejects_bad_labels_and_whitespace_ids(run_dir):
    p = paths(run_dir)
    labels = p["dataset"] / "train" / "labels.csv"
    df = pd.read_csv(labels, dtype=str)
    df.loc[0, "id"] = " train-0 "
    df.loc[1, "id"] = df.loc[2, "id"]
    df.to_csv(labels, index=False)
    code, report = run("check_dataset.py", "--dataset-dir", p["dataset"])
    assert code == 1 and "train split follows the contract" in failed(report)
    detail = next(c["detail"] for c in report["checks"] if c["check"] == "train split follows the contract")
    assert "whitespace" in detail and "duplicate ids" in detail


def test_raw_dataset(tmp_path):
    raw = tmp_path / "raw"
    for split, ids in {"train": ["a", "b", "c"], "test": ["d"]}.items():
        (raw / split / "input").mkdir(parents=True)
        pd.DataFrame({"id": ids, "x": 1}).to_csv(raw / split / "input" / "data.csv", index=False)
        pd.DataFrame({"id": ids, "label": ["yes", "no", "yes"][: len(ids)]}).to_csv(raw / split / "labels.csv", index=False)
    code, _ = run("check_dataset.py", "--raw", "--dataset-dir", raw, "--task-type", "classification")
    assert code == 0
    (raw / "notes.txt").write_text("x")
    code, report = run("check_dataset.py", "--raw", "--dataset-dir", raw, "--task-type", "classification")
    assert code == 1 and "only contract entries at the top level" in failed(report)


def test_raw_dataset_reports_every_problem_at_once(tmp_path):
    raw = tmp_path / "raw"
    rows = {"train": (["a1", "a2", "a2", "a4"], ["yes", "no", "no", ""]), "test": (["t1", "t2"], ["yes", "maybe"])}
    for split, (ids, labels) in rows.items():
        (raw / split / "input").mkdir(parents=True)
        pd.DataFrame({"id": ids, "x": 1}).to_csv(raw / split / "input" / "data.csv", index=False)
        pd.DataFrame({"id": ids, "label": labels}).to_csv(raw / split / "labels.csv", index=False)
    code, report = run("check_dataset.py", "--raw", "--dataset-dir", raw, "--task-type", "classification")
    details = " ".join(c["detail"] for c in report["checks"])
    assert code == 1
    assert "duplicate ids: ['a2']" in details and "1 empty label value(s), ids: ['a4']" in details
    assert "unseen: ['maybe']" in details


def test_scripts_reject_forbidden_references_and_symlinked_artifacts_root(run_dir, tmp_path):
    p = paths(run_dir)
    real_art = tmp_path / "real_artifacts"
    shutil.move(str(p["artifacts"]), str(real_art))
    os.symlink(real_art, p["artifacts"])
    p["infer_py"].write_text(p["infer_py"].read_text() + '\nopen("../../splits/split-0/validation/labels.csv")\n')
    p["train_py"].write_text(p["train_py"].read_text() + f'\nX = "{run_dir}/iterations/iteration-0/x"\n')
    code, report = run("check_scripts.py", "--train-script", p["train_py"], "--inference-script", p["infer_py"],
                       "--run-root", run_dir)
    bad = failed(report)
    assert code == 1
    assert "training_artifacts/ is a real directory, not a symlink" in bad
    assert "inference.py references nothing outside its own folder" in bad
    assert "train.py references nothing outside its own folder" in bad
    assert "train.py has no absolute paths into the run workspace" in bad


def test_smoke_train_flags_leftover_artifacts_and_smoke_only_skips_submitted(run_dir):
    p = paths(run_dir)
    (p["artifacts"] / "old_model.pkl").write_text("stale")
    code, report = run("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train")
    assert code == 1 and "submitted training_artifacts/ has no leftover files" in failed(report)
    code, report = run("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train",
                       "--smoke-only")
    assert code == 0, report


def test_inference_keep_output_does_not_publish_invalid_predictions_and_avoids_pycache(run_dir, tmp_path):
    p = paths(run_dir)
    # Write a helper inside training_artifacts and import it from inference.py -> must NOT create __pycache__.
    (p["artifacts"] / "helper_mod.py").write_text("SCALE = 1.0\n")
    p["infer_py"].write_text(
        "import sys; from pathlib import Path\n"
        + p["infer_py"].read_text().replace("model = pickle.loads", "sys.path.insert(0, str(Path(a.artifacts_dir))); import helper_mod\nmodel = pickle.loads")
    )
    out_ok = tmp_path / "valid_preds.csv"
    code, report = run("check_inference.py", "--inference-script", p["infer_py"], "--artifacts-dir", p["artifacts"],
                       "--split-dir", p["split"] / "mini_train", "--dataset-dir", p["dataset"], "--keep-output", out_ok)
    assert code == 0, report
    assert out_ok.is_file()
    assert not (p["artifacts"] / "__pycache__").exists()

    # Broken inference producing invalid probabilities must NOT publish --keep-output!
    bad_infer = tmp_path / "bad_inference.py"
    bad_infer.write_text(p["infer_py"].read_text().replace("prob[:, k]", "prob[:, k] + 0.5"))
    out_bad = tmp_path / "should_not_exist.csv"
    code, report = run("check_inference.py", "--inference-script", bad_infer, "--artifacts-dir", p["artifacts"],
                       "--split-dir", p["split"] / "mini_train", "--dataset-dir", p["dataset"], "--keep-output", out_bad)
    assert code == 1
    assert not out_bad.exists()


def test_predictions_schema(run_dir, tmp_path):
    p = paths(run_dir)
    df = pd.read_csv(p["preds"], dtype={"id": str})
    bad = tmp_path / "bad.csv"
    df.assign(probability_1=df["probability_1"] + 0.1).to_csv(bad, index=False)
    code, report = run("check_predictions.py", "--predictions", bad, "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"])
    assert code == 1 and "probabilities sum to 1 within 1e-6" in failed(report)
    df.iloc[1:].to_csv(bad, index=False)
    code, report = run("check_predictions.py", "--predictions", bad, "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"])
    assert code == 1 and "one prediction for every sample and no others" in failed(report)
    df.rename(columns={"prediction": "pred"}).to_csv(bad, index=False)
    code, report = run("check_predictions.py", "--predictions", bad, "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"])
    assert code == 1


def test_compute_metrics_float_int_labels_and_expect_checks(run_dir, tmp_path):
    p = paths(run_dir)
    # Float-formatted integer labels like "0.0" / "1.0" must work.
    float_labels = tmp_path / "float_labels.csv"
    ldf = pd.read_csv(p["split"] / "validation" / "labels.csv", dtype=str)
    ldf["numeric_label"] = ldf["numeric_label"].astype(float).astype(str)
    ldf.to_csv(float_labels, index=False)
    code, report = run("compute_metrics.py", "--predictions", p["preds"], "--labels", float_labels,
                       "--dataset-dir", p["dataset"])
    assert code == 0, report

    # Omitting keys in --expect must fail.
    partial_claim = tmp_path / "partial.json"
    partial_claim.write_text(json.dumps({"validation/ACC": report["data"]["metrics"]["validation/ACC"]}))
    code, rep = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                    "--dataset-dir", p["dataset"], "--expect", partial_claim)
    assert code == 1 and "reported metrics include every validation/ metric key" in failed(rep)

    # Same path for --output and --expect must NOT overwrite --expect before verifying!
    fake = {k: 0.99999 for k in report["data"]["metrics"]}
    same_path = tmp_path / "same.json"
    same_path.write_text(json.dumps(fake))
    code, rep = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                    "--dataset-dir", p["dataset"], "--output", same_path, "--expect", same_path)
    assert code == 1
    assert json.loads(same_path.read_text()) == fake

    # NaN and bool in --expect must be rejected.
    nan_claim = {**report["data"]["metrics"], "validation/AUROC": float("nan"), "validation/ACC": True}
    nan_path = tmp_path / "nan.json"
    nan_path.write_text(json.dumps(nan_claim))
    code, rep = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                    "--dataset-dir", p["dataset"], "--expect", nan_path)
    assert code == 1

    # Single-class split with unavailable AUROC must match when --expect also marks it unavailable.
    sc_labels = tmp_path / "sc_labels.csv"
    sc_preds = tmp_path / "sc_preds.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "numeric_label": [1, 1, 1]}).to_csv(sc_labels, index=False)
    pd.DataFrame({"id": ["a", "b", "c"], "prediction": [1, 1, 0],
                  "probability_0": [0.1, 0.2, 0.6], "probability_1": [0.9, 0.8, 0.4]}).to_csv(sc_preds, index=False)
    sc_out = tmp_path / "sc_metrics.json"
    code, _ = run("compute_metrics.py", "--predictions", sc_preds, "--labels", sc_labels,
                  "--dataset-dir", p["dataset"], "--output", sc_out)
    assert code == 0
    assert isinstance(json.loads(sc_out.read_text())["validation/AUROC"], dict)
    code, rep = run("compute_metrics.py", "--predictions", sc_preds, "--labels", sc_labels,
                    "--dataset-dir", p["dataset"], "--expect", sc_out)
    assert code == 0, rep


def test_evaluate_does_not_publish_on_failure(run_dir, tmp_path):
    p = paths(run_dir)
    bad_infer = tmp_path / "bad_infer.py"
    bad_infer.write_text("import sys; sys.exit(1)\n")
    out_dir = tmp_path / "failed_eval"
    code, report = run("evaluate.py", "--inference-script", bad_infer, "--artifacts-dir", p["artifacts"],
                       "--split-dir", p["split"], "--dataset-dir", p["dataset"], "--output-dir", out_dir)
    assert code == 1
    assert not (out_dir / "metrics.json").exists()
    assert not (out_dir / "eval_predictions_validation.csv").exists()


def test_export_detects_drift_swapped_hashes_timeout_and_repeated_runs(run_dir):
    p = paths(run_dir)
    # Repeat check_export.py twice on the same export (must pass both times).
    for _ in range(2):
        code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                           "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"])
        assert code == 0, report

    # Swapping two files' hashes in manifest.md must FAIL!
    manifest = p["best"] / "manifest.md"
    orig_manifest = manifest.read_text()
    lines = orig_manifest.splitlines()
    hash_lines = [i for i, ln in enumerate(lines) if ln.startswith("- ")]
    p0, h0 = lines[hash_lines[0]].split(": ", 1)
    p1, h1 = lines[hash_lines[1]].split(": ", 1)
    lines[hash_lines[0]] = f"{p0}: {h1}"
    lines[hash_lines[1]] = f"{p1}: {h0}"
    manifest.write_text("\n".join(lines) + "\n")
    code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                       "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"])
    assert code == 1 and "manifest.md lists the exact path and SHA-256 of every exported file" in failed(report)
    manifest.write_text(orig_manifest)

    # Timeout in exported inference.py must return structured JSON (exit 1), not a traceback.
    orig_inf = (p["best"] / "model_inference" / "inference.py").read_text()
    (p["best"] / "model_inference" / "inference.py").write_text("import time; time.sleep(5)\n")
    write_manifest(p["best"])
    code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                       "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"], "--timeout", "1")
    assert code == 1 and "exported inference.py finishes within the timeout" in failed(report)

    # Prediction drift beyond default tolerance (1e-5) must fail.
    (p["best"] / "model_inference" / "inference.py").write_text(
        orig_inf.replace("prob[:, k]", "prob[:, k] * 0.999 + 0.0005"))
    write_manifest(p["best"])
    code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                       "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"])
    assert code == 1 and "values reproduce within 1e-05" in failed(report)


def test_best_model_rule_and_cli_validation(run_dir, tmp_path):
    from compare_best import decide
    assert decide("AUROC", "classification", {"validation/AUROC": 0.8}, "split-0", None, None)[0]
    assert not decide("AUROC", "classification", {"validation/AUROC": 0.8}, "split-0", {"validation/AUROC": 0.8}, "split-0")[0]
    assert decide("AUROC", "classification", {"validation/AUROC": 0.7}, "split-1", {"validation/AUROC": 0.8}, "split-0")[0]
    assert decide("MAE", "regression", {"validation/MAE": 1.0}, "split-0", {"validation/MAE": 2.0}, "split-0")[0]
    assert not decide("MAE", "regression", {"train/MAE": 1.0}, "split-0", None, None)[0]
    # Reject NaN and bool values.
    assert not decide("AUROC", "classification", {"validation/AUROC": float("nan")}, "split-0", None, None)[0]
    assert not decide("AUROC", "classification", {"validation/AUROC": True}, "split-0", None, None)[0]
    assert decide("AUROC", "classification", {"validation/AUROC": 0.5}, "split-0", {"validation/AUROC": float("nan")}, "split-0")[0]

    # Passing --best without --best-split must exit 2 (usage error).
    p = paths(run_dir)
    code, _ = run("compare_best.py", "--metric", "AUROC", "--dataset-dir", p["dataset"],
                  "--candidate", p["metrics"], "--candidate-split", "split-0",
                  "--best", p["best"] / "metrics.json")
    assert code == 2


def test_regression_metrics_and_single_class():
    from _common import classification_metrics, regression_metrics
    y = np.array([1.0, 2.0, 3.0, 4.0])
    out = regression_metrics(y, y + 0.5)
    assert out["MAE"] == pytest.approx(0.5) and out["PEARSON"] == pytest.approx(1.0)
    out = classification_metrics(np.array([1, 1, 1]), np.array([1, 1, 0]), np.array([[0.1, 0.9]] * 3))
    assert "unavailable" in out["AUROC"]


def test_metrics_match_agentomics_implementation():
    tasks = pytest.importorskip("agentomics.utils.ml_tasks")
    from _common import classification_metrics, regression_metrics
    rng = np.random.default_rng(1)
    for k in (2, 3):
        y = np.tile(np.arange(k), 30)
        prob = rng.dirichlet(np.ones(k), size=len(y))
        labels = pd.DataFrame({"id": range(len(y)), "numeric_label": y})
        preds = pd.DataFrame({"id": range(len(y)), "prediction": prob.argmax(1),
                              **{f"probability_{i}": prob[:, i] for i in range(k)}})
        theirs = tasks.get_task("classification").score(labels, preds)
        ours = classification_metrics(y, prob.argmax(1), prob)
        for name, value in theirs.items():
            assert ours[name] == pytest.approx(value, abs=1e-12), name
    y = rng.normal(size=50)
    pred = y + rng.normal(scale=0.3, size=50)
    theirs = tasks.get_task("regression").score(pd.DataFrame({"numeric_label": y}), pd.DataFrame({"prediction": pred}))
    ours = regression_metrics(y, pred)
    for name, value in theirs.items():
        assert ours[name] == pytest.approx(value, abs=1e-12), name


@pytest.mark.parametrize("text, canonical", [
    ("cnn", "cnn"),
    ("Ensemble(Random_Forest, hybrid(cnn, transformer))", "ensemble(random_forest, hybrid(cnn, transformer))"),
])
def test_architecture_accepts_the_notation(text, canonical):
    code, report = run("check_architecture.py", text)
    assert code == 0 and report["data"]["architecture"] == canonical


@pytest.mark.parametrize("text", ["xgboost", "ensemble(cnn)", "hybrid(cnn, rnn", "ensemble(cnn, rnn, weights=2)"])
def test_architecture_rejects_other_text(text):
    code, report = run("check_architecture.py", text)
    assert code == 1 and failed(report) == ["architecture uses the Agentomics notation"]


def test_architecture_help_lists_allowed_families():
    proc = subprocess.run([sys.executable, str(SCRIPTS / "check_architecture.py"), "--help"],
                          capture_output=True, text=True, check=True)
    for family in ("random_forest", "gradient_boosted_trees", "transformer", "state_space", "gnn", "other"):
        assert family in proc.stdout


def test_store_split_rewrites_relative_symlinks_writes_manifest_and_refuses_overwrite(tmp_path):
    raw = tmp_path / "raw_reads"
    raw.mkdir()
    ids = ["s0", "s1", "s2", "s3"]
    for sid in ids:
        (raw / f"{sid}.fastq.gz").write_text(f"@{sid}\nACGT\n")

    ds = tmp_path / "dataset"
    (ds / "train" / "input" / "reads").mkdir(parents=True)
    for sid in ids:
        os.symlink((raw / f"{sid}.fastq.gz").resolve(), ds / "train" / "input" / "reads" / f"{sid}.fastq.gz")
    pd.DataFrame({"id": ids, "numeric_label": [0, 1, 0, 1]}).to_csv(ds / "train" / "labels.csv", index=False)
    (ds / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"a": 0, "b": 1},
        "numeric_label_col": "numeric_label", "input_structure": ["reads/"]}))

    attempt_split = tmp_path / "iterations" / "iteration-0" / "split" / "attempt-1" / "split"
    for name, sids in {"train": ["s0", "s1"], "validation": ["s2", "s3"], "mini_train": ["s0", "s1"]}.items():
        reads_dir = attempt_split / name / "input" / "reads"
        reads_dir.mkdir(parents=True)
        for sid in sids:
            # Create a RELATIVE symlink that would break if copied verbatim to a different depth!
            rel_target = os.path.relpath(ds / "train" / "input" / "reads" / f"{sid}.fastq.gz", reads_dir)
            os.symlink(rel_target, reads_dir / f"{sid}.fastq.gz")
        pd.DataFrame({"id": sids, "numeric_label": [0, 1]}).to_csv(attempt_split / name / "labels.csv", index=False)

    dest = tmp_path / "splits" / "split-0"
    code, report = run("store_split.py", "--source-split", attempt_split, "--dest-split", dest, "--dataset-dir", ds)
    assert code == 0, report
    assert (dest / "manifest.md").is_file()
    stored_link = dest / "validation" / "input" / "reads" / "s2.fastq.gz"
    assert stored_link.is_symlink() and os.path.isabs(os.readlink(stored_link))

    # Refuses to overwrite an existing split destination (exit 2).
    code, _ = run("store_split.py", "--source-split", attempt_split, "--dest-split", dest, "--dataset-dir", ds)
    assert code == 2

    # Missing labels.csv in source split reports JSON failure (exit 1), not a traceback.
    broken_split = tmp_path / "broken_split"
    shutil.copytree(attempt_split, broken_split, symlinks=True)
    (broken_split / "validation" / "labels.csv").unlink()
    code, report = run("store_split.py", "--source-split", broken_split, "--dest-split", tmp_path / "splits" / "split-1",
                       "--dataset-dir", ds)
    assert code == 1 and report.get("tool") == "store_split" and not (tmp_path / "splits" / "split-1").exists()


def test_export_best_copies_helpers_verifies_retrain_and_preserves_previous_on_failure(run_dir, tmp_path):
    p = paths(run_dir)
    train_dir = p["train_py"].parent
    # Add a sibling helper module imported by train.py, plus excluded run metadata and cache.
    (train_dir / "feat_helper.py").write_text("COLS = ['f1', 'f2']\n")
    (train_dir / "assignment.md").write_text("do not export\n")
    (train_dir / "train.log").write_text("do not export\n")
    (train_dir / "__pycache__").mkdir(exist_ok=True)
    (train_dir / "__pycache__" / "junk.pyc").write_bytes(b"00")
    p["train_py"].write_text(
        "import sys; from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "import feat_helper\n"
        + p["train_py"].read_text().replace('["f1", "f2"]', "feat_helper.COLS")
    )

    # Add a sibling helper module imported by inference.py as well, plus excluded infer metadata.
    infer_dir = p["infer_py"].parent
    (infer_dir / "infer_helper.py").write_text("COLS = ['f1', 'f2']\n")
    (infer_dir / "assignment.md").write_text("do not export\n")
    (infer_dir / "eval_predictions_dry_run.csv").write_text("do not export\n")
    p["infer_py"].write_text(
        "import sys; from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "import infer_helper\n"
        + p["infer_py"].read_text().replace('["f1", "f2"]', "infer_helper.COLS")
    )

    # Run inside a directory whose path contains a 64-hex-char segment (must not confuse manifest parsing).
    hex_parent = tmp_path / ("a" * 64)
    hex_parent.mkdir()
    best_dir = hex_parent / "published_best"
    code, report = run(
        "export_best.py",
        "--train-dir", train_dir,
        "--infer-dir", infer_dir,
        "--metrics", p["metrics"],
        "--evaluated-predictions", p["preds"],
        "--validation-split", p["split"] / "validation",
        "--dataset-dir", p["dataset"],
        "--best-dir", best_dir,
        "--iteration", "0",
        "--split-id", "split-0",
        "--metric", "AUROC",
        "--mini-train", p["split"] / "mini_train",
    )
    assert code == 0, report
    assert (best_dir / "model_training" / "feat_helper.py").is_file()
    assert (best_dir / "model_inference" / "infer_helper.py").is_file()
    assert (best_dir / "metrics.json").is_file()
    assert (best_dir / "manifest.md").is_file()
    assert not (best_dir / "model_training" / "assignment.md").exists()
    assert not (best_dir / "model_training" / "train.log").exists()
    assert not (best_dir / "model_training" / "__pycache__").exists()
    assert not (best_dir / "model_inference" / "assignment.md").exists()
    assert not (best_dir / "model_inference" / "eval_predictions_dry_run.csv").exists()

    # Check that manifest.md containing a 64-hex-char path in header metadata still passes check_export.py.
    manifest_text = (best_dir / "manifest.md").read_text()
    assert f"- train_dir: `" in manifest_text
    manifest_with_hex_header = manifest_text.replace(
        f"- train_dir: `{train_dir.resolve()}`",
        f"- train_dir: `/{'b' * 64}/iterations/iteration-0/train`",
    )
    (best_dir / "manifest.md").write_text(manifest_with_hex_header)
    code, report = run(
        "check_export.py",
        "--export-dir", best_dir,
        "--validation-split", p["split"] / "validation",
        "--evaluated-predictions", p["preds"],
        "--dataset-dir", p["dataset"],
    )
    assert code == 0, report
    (best_dir / "manifest.md").write_text(manifest_text)

    # Check that a failed export_best.py leaves the existing best_dir untouched.
    orig_manifest = (best_dir / "manifest.md").read_text()
    bad_infer = tmp_path / "broken_infer.py"
    bad_infer.write_text("import sys; sys.exit(1)\n")
    code, report = run(
        "export_best.py",
        "--train-dir", train_dir,
        "--inference-script", bad_infer,
        "--metrics", p["metrics"],
        "--evaluated-predictions", p["preds"],
        "--validation-split", p["split"] / "validation",
        "--dataset-dir", p["dataset"],
        "--best-dir", best_dir,
        "--iteration", "1",
        "--split-id", "split-0",
        "--metric", "AUROC",
    )
    assert code == 1
    assert (best_dir / "manifest.md").read_text() == orig_manifest

    # Removing the sibling helper breaks check_export.py --mini-train retraining verification.
    (best_dir / "model_training" / "feat_helper.py").unlink()
    write_manifest(best_dir)
    code, report = run(
        "check_export.py",
        "--export-dir", best_dir,
        "--validation-split", p["split"] / "validation",
        "--evaluated-predictions", p["preds"],
        "--dataset-dir", p["dataset"],
        "--mini-train", p["split"] / "mini_train",
    )
    assert code == 1 and "exported train.py retrains on mini_train from a fresh working directory" in failed(report)


def test_export_best_safety_guards_metrics_consistency_nested_manifest_and_post_run_mutation(run_dir, tmp_path):
    p = paths(run_dir)
    train_dir = p["train_py"].parent

    # 1. Refuses to overwrite an unrelated directory or input directory (exit 2).
    unrelated = tmp_path / "important_user_data"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("precious")
    code, _ = run(
        "export_best.py",
        "--train-dir", train_dir, "--inference-script", p["infer_py"], "--metrics", p["metrics"],
        "--evaluated-predictions", p["preds"], "--validation-split", p["split"] / "validation",
        "--dataset-dir", p["dataset"], "--best-dir", unrelated,
        "--iteration", "0", "--split-id", "split-0", "--metric", "AUROC",
    )
    assert code == 2 and (unrelated / "keep.txt").read_text() == "precious"

    code, _ = run(
        "export_best.py",
        "--train-dir", train_dir, "--inference-script", p["infer_py"], "--metrics", p["metrics"],
        "--evaluated-predictions", p["preds"], "--validation-split", p["split"] / "validation",
        "--dataset-dir", p["dataset"], "--best-dir", p["dataset"],
        "--iteration", "0", "--split-id", "split-0", "--metric", "AUROC",
    )
    assert code == 2 and (p["dataset"] / "dataset_metadata.json").is_file()

    # 2. Rejects missing/bool/mismatched metrics.json.
    for bad_metrics in [{}, {"validation/AUROC": True}, {**json.loads(p["metrics"].read_text()), "validation/AUROC": 0.123}]:
        m_path = tmp_path / "bad_metrics.json"
        m_path.write_text(json.dumps(bad_metrics))
        code, report = run(
            "export_best.py",
            "--train-dir", train_dir, "--inference-script", p["infer_py"], "--metrics", m_path,
            "--evaluated-predictions", p["preds"], "--validation-split", p["split"] / "validation",
            "--dataset-dir", p["dataset"], "--best-dir", tmp_path / "should_not_publish",
            "--iteration", "0", "--split-id", "split-0", "--metric", "AUROC",
        )
        assert code == 1 and not (tmp_path / "should_not_publish").exists()

    # 3. Supports nested training_artifacts/manifest.md and embeds check_export report in output data.
    (p["artifacts"] / "manifest.md").write_text("nested artifact manifest\n")
    good_best = tmp_path / "best_nested"
    code, report = run(
        "export_best.py",
        "--train-dir", train_dir, "--inference-script", p["infer_py"], "--metrics", p["metrics"],
        "--evaluated-predictions", p["preds"], "--validation-split", p["split"] / "validation",
        "--dataset-dir", p["dataset"], "--best-dir", good_best,
        "--iteration", "0", "--split-id", "split-0", "--metric", "AUROC",
    )
    assert code == 0, report
    assert report["data"]["check_export"]["ok"] is True
    assert (good_best / "model_training" / "training_artifacts" / "manifest.md").is_file()

    # 4. check_export.py catches inference.py mutating training_artifacts/ at runtime.
    mutating_infer = good_best / "model_inference" / "inference.py"
    mutating_infer.write_text(
        mutating_infer.read_text() + '\n(Path(a.artifacts_dir) / "runtime_junk.tmp").write_text("dirty")\n'
    )
    write_manifest(good_best)
    code, report = run(
        "check_export.py",
        "--export-dir", good_best, "--validation-split", p["split"] / "validation",
        "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"],
    )
    assert code == 1 and "export remains unmodified and matches manifest.md after running exported code" in failed(report)


def test_strict_csv_split_feature_integrity_tolerance_and_empty_split_ids(run_dir, tmp_path):
    p = paths(run_dir)

    # 1. Ragged CSV row (extra column that pandas would shift into index) rejected in predictions and labels.
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("id,prediction\njunk,a,3.0\n")
    code, report = run("check_predictions.py", "--predictions", ragged,
                       "--labels", p["split"] / "validation" / "labels.csv", "--dataset-dir", p["dataset"])
    assert code == 1 and "predictions file parses as CSV" in failed(report)

    ragged_labels = tmp_path / "ragged_labels.csv"
    ragged_labels.write_text("id,numeric_label\njunk,a,1\n")
    code, report = run("check_predictions.py", "--predictions", p["preds"],
                       "--labels", ragged_labels, "--dataset-dir", p["dataset"])
    assert code == 1 and "labels file is valid" in failed(report)

    # 2. compare_best.py rejects empty/whitespace split IDs (exit 2).
    code, _ = run("compare_best.py", "--metric", "AUROC", "--dataset-dir", p["dataset"],
                  "--candidate", p["metrics"], "--candidate-split", "   ",
                  "--best", p["best"] / "metrics.json", "--best-split", "split-0")
    assert code == 2
    code, _ = run("compare_best.py", "--metric", "AUROC", "--dataset-dir", p["dataset"],
                  "--candidate", p["metrics"], "--candidate-split", "split-0",
                  "--best", p["best"] / "metrics.json", "--best-split", "")
    assert code == 2

    # 3. compute_metrics.py rejects NaN/inf/negative tolerance and unexpected numeric_label column.
    for bad_tol in ("nan", "inf", "-0.1"):
        code, _ = run("compute_metrics.py", "--predictions", p["preds"],
                      "--labels", p["split"] / "validation" / "labels.csv",
                      "--dataset-dir", p["dataset"], "--expect", p["metrics"], "--tolerance", bad_tol)
        assert code == 2

    extra_col_preds = tmp_path / "extra_col.csv"
    df_p = pd.read_csv(p["preds"], dtype=str)
    df_p["numeric_label"] = "0"
    df_p.to_csv(extra_col_preds, index=False)
    code, report = run("compute_metrics.py", "--predictions", extra_col_preds,
                       "--labels", p["split"] / "validation" / "labels.csv", "--dataset-dir", p["dataset"])
    assert code == 1 and "metrics computed from saved predictions" in failed(report)

    # 4. check_split.py catches modified feature values for valid IDs, symlinked input/ root, and malformed metadata cleanly.
    val_csv = p["split"] / "validation" / "input" / "data.csv"
    orig_val_csv = val_csv.read_text()
    vdf = pd.read_csv(val_csv, dtype=str)
    vdf.loc[0, "f1"] = "999999.0"
    vdf.to_csv(val_csv, index=False)
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1 and "validation/input holds exactly this split's samples" in failed(report)
    val_csv.write_text(orig_val_csv)

    # Symlinked validation/input/ directory must fail.
    real_val_inp = tmp_path / "moved_val_input"
    shutil.move(str(p["split"] / "validation" / "input"), str(real_val_inp))
    os.symlink(real_val_inp, p["split"] / "validation" / "input")
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1 and "validation/input/ is a real directory, not a symlink" in failed(report)
    (p["split"] / "validation" / "input").unlink()
    shutil.move(str(real_val_inp), str(p["split"] / "validation" / "input"))

    # Malformed input_structure (list of dicts) and missing source labels return JSON (exit 1), not tracebacks.
    bad_ds = tmp_path / "bad_meta_ds"
    shutil.copytree(p["dataset"], bad_ds)
    meta = json.loads((bad_ds / "dataset_metadata.json").read_text())
    meta["input_structure"] = [{"name": "data.csv", "type": "file"}]
    (bad_ds / "dataset_metadata.json").write_text(json.dumps(meta))
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", bad_ds)
    assert code == 1 and report.get("tool") == "check_split"

    shutil.copy(p["dataset"] / "dataset_metadata.json", bad_ds / "dataset_metadata.json")
    (bad_ds / "train" / "labels.csv").unlink()
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", bad_ds)
    assert code == 1 and report.get("tool") == "check_split" and "source train/labels.csv is valid" in failed(report)
