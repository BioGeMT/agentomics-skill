#!/usr/bin/env python3
"""Check an architecture written in the Agentomics notation and print its canonical form.

A family is one name from the allowed families list below; use 'other' for a family not listed.
A composition is ensemble(member, member, ...) or hybrid(member, member, ...) with at least 2
members, where each member is a family or a composition. Use ensemble when the members are trained
separately and their predictions are combined; use hybrid when the members are parts of one model
trained as a whole. A random forest or gradient boosted trees model is a family, not an ensemble.

  python check_architecture.py "ensemble(random_forest, hybrid(cnn, transformer))"
"""
from __future__ import annotations

import argparse
import ast

from _common import Report

# The same names and rules as Agentomics (agents/steps/model_architecture.py).
FAMILIES = (
    "linear", "decision_tree", "random_forest", "gradient_boosted_trees", "svm",
    "nearest_neighbors", "naive_bayes", "gaussian_process",
    "mlp", "cnn", "rnn", "transformer", "state_space", "gnn", "other",
)
COMPOSITIONS = ("ensemble", "hybrid")


def normalize(text: str) -> str:
    """Return the canonical form of an architecture, or raise ValueError saying what is wrong."""
    try:
        tree = ast.parse(text.strip().lower(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid syntax: {exc.msg}") from exc
    _check_node(tree.body)
    return ast.unparse(tree)


def _check_node(node: ast.expr) -> None:
    if isinstance(node, ast.Name) and node.id in FAMILIES:
        return
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in COMPOSITIONS
            and len(node.args) >= 2 and not node.keywords):
        for member in node.args:
            _check_node(member)
        return
    raise ValueError(f"'{ast.unparse(node)}' is not a family or a composition with at least 2 members; "
                     f"families: {', '.join(FAMILIES)}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Allowed families: {', '.join(FAMILIES)}\nCompositions: {', '.join(COMPOSITIONS)}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("architecture", help='e.g. cnn or "ensemble(random_forest, hybrid(cnn, transformer))"')
    args = ap.parse_args()
    report = Report("check_architecture")
    canonical = report.run("architecture uses the Agentomics notation", normalize, args.architecture)
    if canonical is not None:
        report.data = {"architecture": canonical}
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
