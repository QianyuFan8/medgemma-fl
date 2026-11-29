# Experiment launchers: predefined comparisons and run queues

Use this directory to reproduce a specified comparison or schedule multiple
runs. These scripts choose configurations, launch training/scoring commands and
organize outputs. The core training algorithms live in
[`src/medgemma_fl/training/`](../src/medgemma_fl/training/); the launchers delegate
to [`src/medgemma_fl/experiments/`](../src/medgemma_fl/experiments/).

For one custom training run, start with [`train/`](../train/). For preparation
from raw inputs, start with [`data_preprocessing/`](../data_preprocessing/README.md)
and the multi-stage [`pipelines/`](../pipelines/README.md) workflows.

| Launcher | Comparison or purpose |
|---|---|
| [`run_silver_federated.py`](run_silver_federated.py) | Current weighted gold/silver student: three independent IID FedAvg, skew FedAvg and skew FedLC jobs on disjoint GPU groups; see the [protocol](../docs/experiments/silver_federated.md) |
| [`run_central_diagnostics.py`](run_central_diagnostics.py) | Earlier five-case centralized diagnostic queue using the one-client job path |
| [`run_epoch_diagnostics.py`](run_epoch_diagnostics.py) | Two centralized trajectories; compare saved epoch 2/5/10 adapters |
| [`run_multiimage_diagnostics.py`](run_multiimage_diagnostics.py) | Centralized language-only QLoRA with 16 independent images |
| [`run_multimodal_tiles60.py`](run_multimodal_tiles60.py) | Two centralized 60-epoch, 16-image-plus-CpG trajectories; saved-epoch train/validation scoring |
| [`run_federated_tiles16.py`](run_federated_tiles16.py) | Four federated 16-image-plus-CpG runs for one LoRA scope |
| [`run_zero_language_diagnostics.py`](run_zero_language_diagnostics.py) | Zero-shot modality controls followed by H&E training with frozen vision and language LoRA |
| [`run_spatial20_inference.py`](run_spatial20_inference.py) | Validation-only 16-versus-20-image comparison using one fixed adapter |

These are research-specific configurations, including earlier diagnostic runs.
They are not all mandatory stages of the current gold/silver workflow, and
`experiments/` is not exclusively historical: the silver federated queue is here
too. Read each launcher's `--help` and protocol before running it; experiments may
launch expensive GPU jobs. Final held-out test scoring follows the separate
[evaluation guide](../docs/EVALUATION.md).

Paths remain stable so existing VM runbooks and archived commands continue to
identify the same experiment. [`tests/`](../tests/README.md) contains software
tests, not these research runs or their performance results.
