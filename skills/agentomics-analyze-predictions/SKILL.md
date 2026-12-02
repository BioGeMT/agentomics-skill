---
name: agentomics-analyze-predictions
description: "Stage worker for the agentomics skill: analyzes saved validation predictions against labels to find where the model succeeds, fails and is biased, as evidence for the next iteration. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Analyze validation predictions

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, exploration, split, evaluation result and `lessons.md`. Use the saved `eval_predictions_validation.csv` and the validation `labels.csv` and `input/`. Do not rerun inference, retrain, or read `reserved/` or test data. To study a subset, filter the saved predictions.

Write an analysis script in the attempt directory and execute it. Examine, as applicable: confusion matrix and per-class errors; calibration and probability distribution by class; errors by input properties found in exploration (length, composition, entity overlap with train, groups); residuals by target range for regression; the most confident errors. Compare validation with training metrics for over- or underfitting signs.

Write `analysis.md` with two output fields:

- `statistics`: measured statistics on successes, failures and biases, each traceable to the script output.
- `insights`: what the evidence suggests about the data and model for future iterations. Do not give concrete implementation recommendations.

Finish with `result.md`. Failure of this stage is nonfatal for the iteration; still report what you could not analyze and why.
