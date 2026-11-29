# Software tests, not the held-out patient test set

This directory checks whether the code behaves correctly. It contains unit,
regression and integration tests, mainly using synthetic patient records and tiny
models. Examples include patient/split leakage rejection, CpG/prompt consistency,
tile selection, weighted loss, CPU distributed synchronization, NVFLARE job
export, and imports from a built wheel outside the checkout.

The separate [`pipelines/silver_labels/tests/`](../pipelines/silver_labels/tests/)
suite checks teacher selection, LIMMA, nested CV, confidence filtering and the
private-handoff contract using synthetic inputs.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s pipelines/silver_labels/tests -v
```

See [test environment and CI instructions](../docs/TESTING.md) for dependencies,
optional R integration and wheel checks. Passing these tests is evidence of
software behavior, not evidence of MedGemma's clinical prediction accuracy or GPU
speedup.

To evaluate saved adapters on real **validation/test patient splits**, use
[`inference/`](../inference/README.md) and the [evaluation guide](../docs/EVALUATION.md).
Those split files are private runtime inputs; they do not belong in `tests/`.
