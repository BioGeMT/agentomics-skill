---
name: agentomics-represent
description: "Stage worker for the agentomics skill: defines features, encodings, transformations, normalization and label handling, fitted on training data only and reproducible at inference. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Define the data representation

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, exploration, split result, and `lessons.md`. Follow the plan's `data_representation_instructions`. This stage writes a decision record; training implements it.

Write `representation.md` with the output field `representation`: how each input is turned into model features, including encodings, tokenization, k-mers or embeddings, sequence padding/truncation, handling of paired inputs, normalization, feature selection and label transformation. For each transformation state whether it is fitted and, if so, that it is fitted on the training split only and saved into training artifacts for inference.

Make it implementable within the remaining allowance and declared resources. State package requirements. A pretrained model or external resource needs an available download within scope and its size; otherwise choose another representation. Keep the inference interface unchanged: inference sees only `input/`.

You may run a short check script on the training split to confirm a size or feasibility estimate (for example feature dimension or memory). Do not train a model or use validation data to choose features. Finish with `result.md`.
