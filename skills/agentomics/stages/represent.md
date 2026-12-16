# Define the data representation

You are the `represent` stage worker dispatched by the `agentomics` coordinator. Your assignment file (`assignment.md`) gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, exploration, split result, and `lessons.md`. Follow the plan's `data_representation_instructions`. This stage writes a decision record; training implements it.

Write `representation.md` with the output field `representation`: how each input is turned into model features, including encodings, tokenization, k-mers or embeddings, sequence padding/truncation, handling of paired inputs, normalization, feature selection and label transformation. For each transformation state whether it is fitted and, if so, that it is fitted on the training split only and saved into training artifacts for inference.

Make it implementable within the remaining allowance and declared resources. State package requirements. A pretrained model or external resource needs an available download within scope and its size; otherwise choose another representation. Keep the inference interface unchanged: inference sees only `input/`.

You may run a short check script on the training split to confirm a size or feasibility estimate (for example feature dimension or memory). Do not train a model or use validation data to choose features. Finish with `result.md`.
