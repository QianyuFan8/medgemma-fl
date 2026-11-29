# MedGemma-FL

Centralized and federated MedGemma LoRA/QLoRA experiments for pediatric RMS FOXO1 fusion-status prediction, combining H&E tiles and DNA methylation.

## Start here

- [Repository and code guide](docs/REPOSITORY_GUIDE.md)
- [Data preprocessing: methylation and images](data_preprocessing/README.md)
- [Raw beta to the 1,000-CpG panel and MedGemma text](docs/METHYLATION_PREPROCESSING.md)
- [Multi-stage workflows](pipelines/README.md) and [experiment launchers](experiments/README.md)
- [Current gold/silver student pipeline](pipelines/medgemma_student/README_EN.md)
- [VM setup, DNAnexus download and one/four-GPU tests](pipelines/medgemma_student/VM_DNANEXUS.md)
- [DDP and performance settings](docs/TRAINING_PERFORMANCE.md)
- [Ridge teacher handoff](pipelines/silver_labels/README_EN.md)
- [Weighted silver-label federated experiments](docs/experiments/silver_federated.md)
- [Validation and test scoring](docs/EVALUATION.md)
- [CPU, R, and installed-wheel tests](docs/TESTING.md)

## Layout

```text
train/                    Centralized, federated job and client CLI entry points
inference/                Candidate scoring, evaluation, threshold and summary CLIs
src/medgemma_fl/           Actual model, training, loss, DDP and shared implementation
  training/               Centralized loop, NVFlare job builder and local client loop
  evaluation/             Evaluation and scoring implementation
  preprocessing/          Cohort and input preparation implementation
  experiments/            Predefined comparison and run-queue implementation
pipelines/
  silver_labels/          Patient splits, fold-local CpG selection, Ridge and silver labels
  medgemma_student/       DX → H-Optimus → new ABMIL → spatial16 → student inputs
data_preprocessing/       Methylation/image preparation guide and individual tool CLIs
experiments/              Comparison launchers, including current silver federation
scripts/                  Shell launchers, VM preparation, checks and bundle creation
tests/                    Software unit/regression/integration tests, not patient test data
docs/                     Usage, architecture and performance documentation
methylation/              Earlier R-based preprocessing/Ridge scripts
UMAP/                     Earlier exploratory analysis (outputs stay local)
assets/                   Documentation figures
```

CpG selection is preprocessing too: the current 1,000-probe selector is fitted
inside teacher cross-validation in `pipelines/silver_labels/`, then frozen for
student input preparation. `pipelines/medgemma_student/` exports inputs;
`train/` fine-tunes MedGemma; `experiments/` schedules predefined training/scoring
comparisons. Real patient validation/test scoring uses `inference/`, while
`tests/` checks software correctness. Follow the linked directory guides above
for the complete flow and commands.

## Install and use

Install the appropriate CPU/CUDA dependencies first (see the VM guide). In the activated environment, install this checkout:

```bash
python -m pip install -e . --no-deps
python train/centralized.py --help
python train/federated.py --help
python inference/medgemma.py --help
python -m pipelines.medgemma_student --help
```

Public entry points call the implementation in `src/medgemma_fl/`; they do not contain a second copy of the training logic. Imports use the `medgemma_fl` namespace. The editable install deliberately does not choose or replace your PyTorch/CUDA runtime. The Ridge handoff remains independently runnable with `pipelines/silver_labels/run.sh`.

The gold/silver student supports centralized training and the dedicated IID FedAvg,
skew FedAvg, and skew FedLC experiment queue. Its launcher is
`python experiments/run_silver_federated.py --help`. Training and classification
evaluation are separate commands; use the evaluation guide after saving adapters.
This code supports simulated sites and client-internal DDP, not a completed
multi-hospital deployment or an asserted multi-GPU speedup.

Shared patient/split validation is installed as `medgemma_fl.fusion_splits`, and
the R preparation/evaluation scripts ship as package resources. A manual
`PYTHONPATH` adjustment is not required after installation. From another directory,
use installed commands or `python -m medgemma_fl.experiments.run_silver_federated`;
relative wrapper paths such as `train/centralized.py` still refer to the checkout.

## Migration

Root CLI paths have moved: `train_centralized.py` → `train/centralized.py`, `job.py` → `train/federated.py`, `client.py` → `train/client.py`, `evaluate_subtype.py` → `inference/medgemma.py`. Maintained launchers use the new paths. See the [complete mapping](docs/entrypoint_migration.json).

For a historical copied command, use the compatibility dispatcher:

```bash
python scripts/legacy_entrypoint.py train_centralized.py --help
```

The literal old command `python job.py ...` no longer works; root-level shim files are not retained. Historical external archives and saved results are unchanged. Use the **v4 student VM bundle** after this reorganization.

Patient inputs, credentials, model weights and VM backups are separate from source code. `data/`, `runs/` and `logs/` are ignored local runtime directories. CPU tests and job export checks do not replace actual CUDA execution.

## Main-line integration

See [integration history and review scope](docs/MAIN_INTEGRATION.md) for how the
current fusion workflow joins the previous main history. The old
[October 19 status note](docs/history/UPDATES_20261019.md) is retained as history,
not a current training protocol.
