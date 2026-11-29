# Prediction and evaluation on patient splits

This directory provides inference and research evaluation entry points. It
scores saved models on prepared patient inputs and produces predictions and
metrics, including patient-level validation and test results.

| Entry point | Purpose |
|---|---|
| [`medgemma.py`](medgemma.py) | Score a saved centralized adapter with candidate answers; includes baseline modes |
| [`federated.py`](federated.py) | Score a saved global federated adapter and verify its metadata |
| [`baselines.py`](baselines.py) | Run baseline evaluations |
| [`threshold.py`](threshold.py) | Threshold analysis; choose thresholds using validation, not test |
| [`summary.py`](summary.py) | Summarize experiment results |
| [`check_context.py`](check_context.py) | Check multimodal context/token fit before a run |

See [validation/test commands and patient-level metric fields](../docs/EVALUATION.md).
Use validation or a fixed schedule to choose a checkpoint and scoring rule, then
score the fixed choice on the held-out test split. Candidate-score classification
metrics are separate from the training loop's validation loss.

The implementations live in
[`src/medgemma_fl/evaluation/`](../src/medgemma_fl/evaluation/).
[`tests/`](../tests/README.md) instead checks software correctness with synthetic
fixtures; it is not the patient test cohort.
