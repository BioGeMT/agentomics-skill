"""Each validator passes a correct synthetic run and fails the specific rule it guards."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import failed, run, write_manifest


def paths(r):
    s = r / "splits" / "split-0"
    it = r / "iterations" / "iteration-0"
    return {"dataset": r / "dataset", "split": s, "train_py": it / "train" / "train.py",
            "infer_py": it / "infer" / "inference.py", "artifacts": it / "train" / "training_artifacts",
            "preds": it / "evaluate" / "validation_predictions.csv", "best": r / "best-staging"}


def test_full_run_passes_every_validator(run_dir, tmp_path):
    p = paths(run_dir)
    m = tmp_path / "metrics.json"
    calls = [
        ("check_dataset.py", "--dataset-dir", p["dataset"], "--reserved", run_dir / "reserved" / "test"),
        ("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"]),
        ("check_scripts.py", "--train-script", p["train_py"], "--inference-script", p["infer_py"], "--run-root", run_dir),
        ("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train"),
        ("check_inference.py", "--inference-script", p["infer_py"], "--artifacts-dir", p["artifacts"],
         "--split-dir", p["split"] / "mini_train", "--dataset-dir", p["dataset"]),
        ("check_predictions.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
         "--dataset-dir", p["dataset"]),
        ("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
         "--dataset-dir", p["dataset"], "--output", m),
        ("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
         "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"]),
    ]
    for call in calls:
        code, report = run(*call)
        assert code == 0, (call[0], failed(report) or report)
    metrics = json.loads(m.read_text())
    assert set(metrics) == {f"validation/{k}" for k in ["ACC", "AUPRC", "AUROC", "F1", "LOG_LOSS", "MCC"]}
    assert metrics["validation/AUROC"] > 0.8
    code, report = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"], "--expect", m)
    assert code == 0


def test_split_rejects_overlap_and_wrong_mini_train(run_dir):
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
    assert "mini_train has min(100, available) samples per class" in bad
    assert "validation/input holds exactly this split's samples" in bad


def test_split_rejects_interface_change(run_dir):
    p = paths(run_dir)
    (p["split"] / "validation" / "input" / "extra.csv").write_text("id\n")
    code, report = run("check_split.py", "--split-dir", p["split"], "--dataset-dir", p["dataset"])
    assert code == 1 and "validation follows the contract" in failed(report)


def test_dataset_rejects_bad_labels(run_dir):
    p = paths(run_dir)
    labels = p["dataset"] / "train" / "labels.csv"
    df = pd.read_csv(labels, dtype=str)
    df.loc[1, "id"] = df.loc[0, "id"]
    df.to_csv(labels, index=False)
    code, report = run("check_dataset.py", "--dataset-dir", p["dataset"])
    assert code == 1 and "train split follows the contract" in failed(report)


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


def test_scripts_reject_forbidden_references(run_dir):
    p = paths(run_dir)
    p["infer_py"].write_text(p["infer_py"].read_text() + '\nopen("../../splits/split-0/validation/labels.csv")\n')
    p["train_py"].write_text(p["train_py"].read_text() + f'\nX = "{run_dir}/iterations/iteration-0/x"\n')
    code, report = run("check_scripts.py", "--train-script", p["train_py"], "--inference-script", p["infer_py"],
                       "--run-root", run_dir)
    bad = failed(report)
    assert code == 1
    assert "inference.py references nothing outside its own folder" in bad
    assert "train.py references nothing outside its own folder" in bad
    assert "train.py has no absolute paths into the run workspace" in bad


def test_smoke_train_flags_leftover_artifacts(run_dir):
    p = paths(run_dir)
    (p["artifacts"] / "old_model.pkl").write_text("stale")
    code, report = run("smoke_train.py", "--train-script", p["train_py"], "--mini-train", p["split"] / "mini_train")
    assert code == 1 and "submitted training_artifacts/ has no leftover files" in failed(report)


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


def test_metric_claims_are_verified(run_dir, tmp_path):
    p = paths(run_dir)
    claim = tmp_path / "claim.json"
    claim.write_text(json.dumps({"validation/AUROC": 0.99999}))
    code, report = run("compute_metrics.py", "--predictions", p["preds"], "--labels", p["split"] / "validation" / "labels.csv",
                       "--dataset-dir", p["dataset"], "--expect", claim)
    assert code == 1


def test_export_detects_drift(run_dir):
    p = paths(run_dir)
    (p["best"] / "model_inference" / "inference.py").write_text(
        (p["best"] / "model_inference" / "inference.py").read_text().replace("prob[:, k]", "prob[:, k] * 0.999 + 0.0005"))
    write_manifest(p["best"])
    code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                       "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"])
    assert code == 1 and "values reproduce within 1e-09" in failed(report)


def test_export_detects_manifest_mismatch(run_dir):
    p = paths(run_dir)
    (p["best"] / "runtime_info" / "python.txt").write_text("changed")
    code, report = run("check_export.py", "--export-dir", p["best"], "--validation-split", p["split"] / "validation",
                       "--evaluated-predictions", p["preds"], "--dataset-dir", p["dataset"])
    assert code == 1 and "manifest.md lists the SHA-256 of every exported file" in failed(report)


def test_best_model_rule():
    from compare_best import decide
    assert decide("AUROC", "classification", {"validation/AUROC": 0.8}, "split-0", None, None)[0]
    assert not decide("AUROC", "classification", {"validation/AUROC": 0.8}, "split-0", {"validation/AUROC": 0.8}, "split-0")[0]
    assert decide("AUROC", "classification", {"validation/AUROC": 0.7}, "split-1", {"validation/AUROC": 0.8}, "split-0")[0]
    assert decide("MAE", "regression", {"validation/MAE": 1.0}, "split-0", {"validation/MAE": 2.0}, "split-0")[0]
    assert not decide("MAE", "regression", {"train/MAE": 1.0}, "split-0", None, None)[0]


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
