"""Synthetic Agentomics runs for exercising the validators."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "agentomics" / "scripts"
sys.path.insert(0, str(SCRIPTS))

TRAIN_PY = '''
import argparse, pickle
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression

p = argparse.ArgumentParser()
p.add_argument("--train-data"); p.add_argument("--validation-data"); p.add_argument("--artifacts-dir")
a = p.parse_args()
x = pd.read_csv(Path(a.train_data) / "input" / "data.csv", dtype={"id": str})
y = pd.read_csv(Path(a.train_data) / "labels.csv", dtype={"id": str})
x = x.merge(y, on="id")
model = LogisticRegression().fit(x[["f1", "f2"]], x["numeric_label"])
Path(a.artifacts_dir).mkdir(parents=True, exist_ok=True)
(Path(a.artifacts_dir) / "model.pkl").write_bytes(pickle.dumps(model))
print("epoch 1 done")
'''

INFERENCE_PY = '''
import argparse, pickle
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--input"); p.add_argument("--output"); p.add_argument("--artifacts-dir")
a = p.parse_args()
model = pickle.loads((Path(a.artifacts_dir) / "model.pkl").read_bytes())
x = pd.read_csv(Path(a.input) / "data.csv", dtype={"id": str})
prob = model.predict_proba(x[["f1", "f2"]])
out = pd.DataFrame({"id": x["id"], "prediction": prob.argmax(1)})
for k in range(prob.shape[1]):
    out[f"probability_{k}"] = prob[:, k]
out.to_csv(a.output, index=False)
'''


def run(script: str, *args) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True)
    try:
        report = json.loads(proc.stdout) if proc.stdout.strip() else {"stderr": proc.stderr}
    except json.JSONDecodeError:
        report = {"stdout": proc.stdout, "stderr": proc.stderr}
    return proc.returncode, report


def failed(report: dict) -> list[str]:
    return [c["check"] for c in report.get("checks", []) if not c["ok"]]


def write_split(folder: Path, frame: pd.DataFrame) -> None:
    (folder / "input").mkdir(parents=True, exist_ok=True)
    frame[["id", "f1", "f2"]].to_csv(folder / "input" / "data.csv", index=False)
    frame[["id", "numeric_label"]].to_csv(folder / "labels.csv", index=False)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A prepared dataset, an accepted split, a trained model, inference, evaluation and an export."""
    rng = np.random.default_rng(0)
    n = 400
    data = pd.DataFrame({"id": [f"train-{i}" for i in range(n)], "f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    data["numeric_label"] = (data["f1"] + 0.5 * rng.normal(size=n) > 0).astype(int)
    dataset = tmp_path / "dataset"
    write_split(dataset / "train", data)
    (dataset / "dataset_metadata.json").write_text(json.dumps({
        "task_type": "classification", "label_to_scalar": {"neg": 0, "pos": 1},
        "numeric_label_col": "numeric_label", "input_structure": ["data.csv"]}))
    test = pd.DataFrame({"id": [f"test-{i}" for i in range(50)], "f1": rng.normal(size=50), "f2": rng.normal(size=50)})
    test["numeric_label"] = (test["f1"] > 0).astype(int)
    write_split(tmp_path / "reserved" / "test", test)

    split = tmp_path / "splits" / "split-0"
    val = data.groupby("numeric_label", group_keys=False).sample(frac=0.2, random_state=0)
    train = data.drop(val.index)
    mini = train.groupby("numeric_label").head(100)
    for name, frame in {"train": train, "validation": val, "mini_train": mini}.items():
        write_split(split / name, frame)

    attempt = tmp_path / "iterations" / "iteration-0"
    (attempt / "train").mkdir(parents=True)
    (attempt / "infer").mkdir(parents=True)
    (attempt / "train" / "train.py").write_text(TRAIN_PY)
    (attempt / "infer" / "inference.py").write_text(INFERENCE_PY)
    artifacts = attempt / "train" / "training_artifacts"
    subprocess.run([sys.executable, attempt / "train" / "train.py", "--train-data", split / "train",
                    "--validation-data", split / "validation", "--artifacts-dir", artifacts], check=True)
    eval_dir = attempt / "evaluate" / "attempt-1"
    code, report = run(
        "evaluate.py",
        "--inference-script", attempt / "infer" / "inference.py",
        "--artifacts-dir", artifacts,
        "--split-dir", split,
        "--dataset-dir", dataset,
        "--output-dir", eval_dir,
    )
    assert code == 0, report

    best = tmp_path / "best-staging"
    shutil.copytree(attempt / "train", best / "model_training")
    (best / "model_inference").mkdir()
    shutil.copy(attempt / "infer" / "inference.py", best / "model_inference" / "inference.py")
    shutil.copy(eval_dir / "metrics.json", best / "metrics.json")
    (best / "runtime_info").mkdir()
    (best / "runtime_info" / "python.txt").write_text(sys.version)
    write_manifest(best)
    return tmp_path


def write_manifest(best: Path) -> None:
    lines = ["# Manifest", ""]
    manifest_path = best / "manifest.md"
    for path in sorted(p for p in best.rglob("*") if p.is_file() and p != manifest_path):
        lines.append(f"- {path.relative_to(best).as_posix()}: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    manifest_path.write_text("\n".join(lines) + "\n")
