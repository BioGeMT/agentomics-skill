#!/usr/bin/env python3
"""Write the three small datasets used by evals.json.

  python evals/make_fixtures.py OUTPUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    rng = np.random.default_rng(7)

    # 1. Tabular binary classification, flat CSVs with a held-out test file.
    n = 1200
    x = rng.normal(size=(n, 6))
    score = 1.2 * x[:, 0] - 0.8 * x[:, 1] + 0.6 * x[:, 2] * x[:, 3] + rng.normal(scale=0.8, size=n)
    frame = pd.DataFrame(x, columns=[f"marker_{i}" for i in range(6)])
    frame.insert(0, "sample_id", [f"S{i:05d}" for i in range(n)])
    frame["outcome"] = np.where(score > 0, "responder", "non_responder")
    d = out / "classification"
    d.mkdir(parents=True, exist_ok=True)
    frame.iloc[:1000].to_csv(d / "train.csv", index=False)
    frame.iloc[1000:].to_csv(d / "test.csv", index=False)

    # 2. Regression with a skewed target and one group column that must not cross splits.
    n = 900
    x = rng.normal(size=(n, 5))
    donor = rng.integers(0, 30, size=n)
    target = np.exp(0.5 * x[:, 0] + 0.3 * x[:, 1] + 0.2 * rng.normal(size=30)[donor] + rng.normal(scale=0.3, size=n))
    frame = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(5)])
    frame.insert(0, "donor", [f"D{v:02d}" for v in donor])
    frame["half_life_hours"] = target
    d = out / "regression"
    d.mkdir(parents=True, exist_ok=True)
    frame.to_csv(d / "measurements.csv", index=False)

    # 3. Broken: duplicate ids, empty labels and a third class appearing only in the test file.
    d = out / "broken"
    d.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"id": ["a1", "a2", "a2", "a4", "a5", "a6"], "x": [0.1, 0.4, 0.4, 0.9, 0.2, 0.7],
                          "label": ["yes", "no", "no", "", "yes", "no"]})
    frame.to_csv(d / "train.csv", index=False)
    pd.DataFrame({"id": ["t1", "t2"], "x": [0.3, 0.8], "label": ["yes", "maybe"]}).to_csv(d / "test.csv", index=False)
    print(f"wrote fixtures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
