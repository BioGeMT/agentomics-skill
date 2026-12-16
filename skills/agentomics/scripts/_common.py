"""Shared contract, metrics and reporting for the Agentomics validators.

The rules mirror Agentomics (BioGeMT/agentomics-ml): src/agentomics/datasets/data_contract.py,
src/agentomics/utils/ml_tasks/ and the step validators in src/agentomics/agents/steps/.
Requires Python 3.10+, numpy, pandas and scikit-learn (scipy for regression correlations).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN, VALIDATION, MINI_TRAIN, TEST_PREFIX = "train", "validation", "mini_train", "test"
INPUT_DIR, LABELS_FILE = "input", "labels.csv"
DATASET_METADATA = "dataset_metadata.json"
ID, LABEL, NUMERIC_LABEL, PREDICTION = "id", "label", "numeric_label", "prediction"
PROBABILITY_PREFIX = "probability_"
# Rows in mini_train: per class for classification, in total for regression. Matches Agentomics
# (MINI_TRAIN_SAMPLES_PER_CLASS / MINI_TRAIN_SAMPLE_COUNT): enough to exercise train.py and inference.py, small enough to run in seconds.
MINI_TRAIN_COUNT = 100
# Seconds a smoke run of train.py or inference.py may take: the 10-minute per-training-command default in references/run-protocol.md.
SCRIPT_TIMEOUT_SECONDS = 600
# Recomputing metrics from the same saved predictions differs only by floating-point rounding; a larger gap means different numbers.
METRIC_TOLERANCE = 1e-9
# Re-running exported inference on the same input can differ slightly on float32 GPU kernels while real drift is much larger.
EXPORT_PREDICTION_TOLERANCE = 1e-5
# Class probabilities must sum to 1 per row; this allows float32 rounding (about 7 significant digits) in a model's softmax output.
PROBABILITY_SUM_TOLERANCE = 1e-6
# Probabilities are clipped to [eps, 1 - eps] before log loss so a confident miss gives a large finite loss, not infinity.
LOG_LOSS_EPS = 1e-15
TASK_TYPES = ("classification", "regression")


class Report:
    """Collects named checks and prints one JSON report; exit code 1 when any check failed."""

    def __init__(self, tool: str):
        self.tool = tool
        self.checks: list[dict] = []
        self.data: dict = {}

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        """Record a check; the detail explains a failure and is dropped when the check passes."""
        self.checks.append({"check": name, "ok": bool(ok), "detail": "" if ok else detail})
        return bool(ok)

    def run(self, name: str, fn, *args, **kwargs):
        """Run fn; a ValueError becomes a failed check. Returns fn's result or None."""
        try:
            result = fn(*args, **kwargs)
        except ValueError as exc:
            self.check(name, False, str(exc))
            return None
        self.check(name, True)
        return result

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks)

    def finish(self) -> int:
        out = {"tool": self.tool, "ok": self.ok, "checks": self.checks}
        if self.data:
            out["data"] = self.data
        print(json.dumps(out, indent=2, default=_json_default))
        return 0 if self.ok else 1


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def fail_usage(message: str) -> None:
    print(json.dumps({"ok": False, "error": message}), file=sys.stderr)
    sys.exit(2)


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def subprocess_env() -> dict[str, str]:
    """Environment for executing generated scripts without dirtying artifact folders with __pycache__."""
    return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def parse_int_series(series: pd.Series, column_name: str) -> pd.Series:
    """Parse integer values written as text or float-like integers (e.g. '0.0'); reject non-integers."""
    nums = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
    bad_mask = nums.isna() | ~np.isfinite(nums) | (nums != np.round(nums))
    if bad_mask.any():
        bad = series[bad_mask].drop_duplicates().head(10).tolist()
        raise ValueError(f"non-integer {column_name} values: {bad}")
    return nums.astype(int)


# ---------- dataset contract ----------

def is_valid_input_structure(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(x, str) and bool(x) for x in value)


def input_structure(input_dir: Path) -> list[str]:
    """Sorted top-level entries of input/; directories end with '/'."""
    return sorted(f"{p.name}/" if p.is_dir() else p.name for p in Path(input_dir).iterdir())


def check_input_structure(input_dir: Path, expected: list[str]) -> None:
    if not is_valid_input_structure(expected):
        raise ValueError(f"invalid input_structure {expected!r}: expected a non-empty list of strings")
    actual = input_structure(input_dir)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))[:10]
        extra = sorted(set(actual) - set(expected))[:10]
        raise ValueError(f"{input_dir} does not match the train/input/ interface. Missing: {missing}; extra: {extra}")


def read_strict_csv(path: Path, sep: str = ",") -> pd.DataFrame:
    """Read a CSV/TSV as strings, rejecting any row whose field count differs from the header."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter=sep)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"{path} is empty") from exc
            if not header:
                raise ValueError(f"{path} has an empty header")
            n_cols = len(header)
            rows = []
            for row_num, row in enumerate(reader, start=2):
                if not row:
                    continue
                if len(row) != n_cols:
                    raise ValueError(f"{path}: line {row_num} has {len(row)} fields, expected {n_cols}")
                rows.append(row)
    except (csv.Error, OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} could not be parsed as CSV: {exc}") from exc
    return pd.DataFrame(rows, columns=header, dtype=str)


def read_labels(path: Path, value_column: str, numeric: bool = False) -> pd.DataFrame:
    """Read labels.csv with exactly columns id,<value_column>; reject empty, duplicate or invalid rows."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Labels file does not exist: {path}")
    df = read_strict_csv(path)
    if list(df.columns) != [ID, value_column] and set(df.columns) != {ID, value_column}:
        raise ValueError(f"{path} must contain exactly columns {sorted([ID, value_column])}, found {list(df.columns)}")
    if len(df.columns) != 2:
        raise ValueError(f"{path} must contain exactly columns {sorted([ID, value_column])}, found {list(df.columns)}")
    if df.empty:
        raise ValueError(f"{path} contains no label rows")
    problems = []  # report every problem in one pass, not just the first
    raw_ids = df[ID]
    ids = raw_ids.str.strip()
    if (ids == "").any():
        problems.append(f"{(ids == '').sum()} empty id(s)")
    ws_ids = raw_ids[(ids != "") & (raw_ids != ids)].drop_duplicates().head(10).tolist()
    if ws_ids:
        problems.append(f"ids with leading or trailing whitespace: {ws_ids} (up to 10)")
    dups = ids[(ids != "") & ids.duplicated()].drop_duplicates().head(10).tolist()
    if dups:
        problems.append(f"duplicate ids: {dups} (up to 10)")
    values = df[value_column].str.strip()
    empty = values == ""
    if empty.any():
        problems.append(f"{empty.sum()} empty {value_column} value(s), ids: {ids[empty].head(10).tolist()}")
    multi = values[values.str.startswith("[") & values.str.endswith("]")].head(10).tolist()
    if multi:
        problems.append(f"multi-label values {multi}; only single-label tasks are supported")
    if numeric:
        nums = pd.to_numeric(values[~empty], errors="coerce")
        bad = values[~empty][nums.isna() | nums.isin([np.inf, -np.inf])].drop_duplicates().head(10).tolist()
        if bad:
            problems.append(f"non-numeric or non-finite {value_column} values: {bad}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return df


def check_split_folder(split_dir: Path, value_column: str, expected_structure: list[str] | None, numeric: bool) -> pd.DataFrame:
    split_dir = Path(split_dir)
    if not (split_dir / INPUT_DIR).is_dir() or not (split_dir / LABELS_FILE).is_file():
        raise ValueError(f"{split_dir} must contain input/ and labels.csv")
    extra = sorted(p.name for p in split_dir.iterdir() if p.name not in {INPUT_DIR, LABELS_FILE})
    if extra:
        raise ValueError(f"{split_dir} has unsupported entries {extra}; allowed: input/, labels.csv")
    labels = read_labels(split_dir / LABELS_FILE, value_column, numeric=numeric)
    if expected_structure is not None:
        check_input_structure(split_dir / INPUT_DIR, expected_structure)
    return labels


def load_metadata(dataset_dir: Path) -> dict:
    root = Path(dataset_dir)
    path = root / DATASET_METADATA
    if not path.is_file():
        alt = root / "metadata.json"
        if alt.is_file():
            path = alt
        else:
            raise ValueError(f"{path} is missing")
    try:
        meta = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{path} must contain a JSON object")
    if meta.get("task_type") not in TASK_TYPES:
        raise ValueError(f"{path}: task_type must be one of {TASK_TYPES}")
    if meta["task_type"] == "classification":
        mapping = meta.get("label_to_scalar")
        if mapping is None and isinstance(meta.get("task_metadata"), dict):
            mapping = meta["task_metadata"].get("label_to_scalar")
        if not isinstance(mapping, dict) or len(mapping) < 2:
            raise ValueError(f"{path}: label_to_scalar must map at least 2 classes for classification")
        bad_vals = [v for v in mapping.values() if not isinstance(v, int) or isinstance(v, bool)]
        if bad_vals:
            raise ValueError(f"{path}: label_to_scalar values must be integers, got {bad_vals[:10]}")
        values = sorted(mapping.values())
        if values != list(range(len(values))):
            raise ValueError(f"{path}: label_to_scalar values must be 0..K-1, got {values}")
        meta = {**meta, "label_to_scalar": mapping}
    return meta


def class_ids(meta: dict) -> list[int]:
    return sorted(meta["label_to_scalar"].values())


# ---------- generated-script portability ----------

FORBIDDEN_REFERENCES = [
    (r"(['\"])[^'\"]*iteration[-_]\d+[^'\"]*\1", "an iteration folder"),
    (r"(['\"])[^'\"]*attempt-\d+[^'\"]*\1", "an attempt folder"),
    (r"(['\"])[^'\"]*split[-_]\d+[^'\"]*\1", "a versioned split folder"),
    (r"(['\"])[^'\"]*\breserved/[^'\"]*\1", "reserved/ test data"),
    (r"supplementary/", "supplementary/ (copy needed files next to the script)"),
]


def forbidden_references(text: str, extra: list[tuple[str, str]] = ()) -> list[str]:
    found = []
    for pattern, what in [*FORBIDDEN_REFERENCES, *extra]:
        match = re.search(pattern, text)
        if match:
            found.append(f"references {what}: {match.group(0)[:80]}")
    return found


# ---------- metrics (definitions from agentomics/utils/ml_tasks) ----------

CLASSIFICATION_METRICS = {"ACC": True, "AUPRC": True, "AUROC": True, "F1": True, "LOG_LOSS": False, "MCC": True}
REGRESSION_METRICS = {"MSE": False, "RMSE": False, "MAE": False, "MAPE": False, "PEARSON": True, "SPEARMAN": True, "R2": True}


def higher_is_better(task_type: str, metric: str) -> bool:
    table = CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
    if metric not in table:
        raise ValueError(f"Unknown {task_type} metric {metric}; choose from {sorted(table)}")
    return table[metric]


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss,
                                 matthews_corrcoef, roc_auc_score)
    binary = y_prob.shape[1] == 2
    fns = {
        "ACC": lambda: accuracy_score(y_true, y_pred),
        "AUPRC": lambda: average_precision_score(y_true, y_prob[:, 1]) if binary
        else average_precision_score(y_true, y_prob, average="macro"),
        "AUROC": lambda: roc_auc_score(y_true, y_prob[:, 1]) if binary
        else roc_auc_score(y_true, y_prob, multi_class="ovr"),
        "F1": lambda: f1_score(y_true, y_pred, average="macro"),
        "LOG_LOSS": lambda: log_loss(y_true, np.clip(y_prob, LOG_LOSS_EPS, 1 - LOG_LOSS_EPS), labels=list(range(y_prob.shape[1]))),
        "MCC": lambda: matthews_corrcoef(y_true, y_pred),
    }
    return _evaluate(fns)


def regression_metrics(y_true, y_pred) -> dict:
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, mean_squared_error,
                                 r2_score)

    def corr(fn):
        r = fn(np.asarray(y_true, float), np.asarray(y_pred, float))[0]
        return float(r) if np.isfinite(r) else 0.0

    fns = {
        "MSE": lambda: mean_squared_error(y_true, y_pred),
        "RMSE": lambda: float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": lambda: mean_absolute_error(y_true, y_pred),
        "MAPE": lambda: mean_absolute_percentage_error(y_true, y_pred),
        "PEARSON": lambda: corr(pearsonr),
        "SPEARMAN": lambda: corr(spearmanr),
        "R2": lambda: r2_score(y_true, y_pred),
    }
    return _evaluate(fns)


def _evaluate(fns: dict) -> dict:
    """Each metric is a float, or {'unavailable': reason}; never imputed."""
    out = {}
    for name, fn in fns.items():
        try:
            value = float(fn())
            out[name] = value if math.isfinite(value) else {"unavailable": f"non-finite value {value}"}
        except Exception as exc:  # sklearn raises several types, e.g. for a single-class split
            out[name] = {"unavailable": f"{type(exc).__name__}: {exc}"}
    return out


def probability_columns(columns) -> list[str]:
    cols = [c for c in columns if c.startswith(PROBABILITY_PREFIX)]
    return sorted(cols, key=lambda c: int(c.removeprefix(PROBABILITY_PREFIX)))
