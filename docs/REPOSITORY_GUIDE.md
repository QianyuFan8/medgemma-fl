# Repository and code guide

## Entry points and implementations

Public CLI wrappers call the installed `medgemma_fl` package; they do not duplicate training logic.

| Directory | Purpose |
|---|---|
| `train/` | Centralized training, federated job creation, and client training entry points |
| [`inference/`](../inference/README.md) | Model predictions and patient-level validation/test evaluation |
| `src/medgemma_fl/` | Models, LoRA, loss functions, DDP, and shared implementations |
| [`data_preprocessing/`](../data_preprocessing/README.md) | Both modalities: methylation QC/panel selection and WSI/ABMIL/image preparation |
| `pipelines/silver_labels/` | Patient splits, subtype policy, fold-local CpG selection, and Ridge teacher |
| `pipelines/medgemma_student/` | DX download, fresh ABMIL, spatial16, and weighted student inputs |
| [`experiments/`](../experiments/README.md) | Predefined comparison/run queues, including current silver federation and earlier ablations |
| `scripts/` | Launchers, hardware benchmarks, checks, and private bundle construction |
| [`tests/`](../tests/README.md) | Software unit/regression/integration tests, not the held-out patient cohort |
| `docs/` | English documentation and entry-point migration map |
| `methylation/` | Earlier R-based preprocessing and Ridge code |
| `UMAP/` | Exploratory analysis code; generated results remain local |
| `assets/` | Documentation illustrations |

`data/`, `runs/`, `logs/`, private inputs, weights, and backups are not source code and must not be committed.

## Follow an input through the workflow

1. **Methylation:** raw beta measurements undergo QC; the teacher fits CpG
   selection inside nested CV and exports a fixed 1,000-probe panel plus imputed
   beta values. See [exact sources and artifacts](METHYLATION_PREPROCESSING.md).
   The older `prepare_comet_subtype.py prepare` entry point uses a separate
   top-fraction LIMMA protocol, not a fixed 1,000-probe rule.
2. **Images and multimodal export:** the student workflow joins that panel with
   WSI, fits fresh ABMIL on training patients, selects Spatial16 images, and
   exports images plus CpG text with split/label-weight provenance.
3. **Training:** `train/` launches a single centralized run or federated job.
   `experiments/` schedules predeclared comparisons using those training entries.
4. **Evaluation:** `inference/` scores saved adapters on validation and test
   patients. `tests/` checks software behavior; passing it does not measure
   prediction accuracy on those patients.

The [`pipelines/` guide](../pipelines/README.md) describes the ordered teacher and
student workflows. The student preparation CLI itself does not fine-tune
MedGemma. The silver federated training queue is
`experiments/run_silver_federated.py`. Directory paths are retained for existing
VM commands; each directory now has a task-oriented guide.

## Training code to read

- `train/centralized.py` calls `src/medgemma_fl/training/centralized.py`.
- `train/federated.py` calls `src/medgemma_fl/training/federated.py`.
- `train/client.py` calls `src/medgemma_fl/training/client.py` and is normally launched by NVFlare.
- `weighted_sft.py` implements patient-weighted answer-token loss.
- `distributed_training.py` implements client-internal distributed training support.
- `training_performance.py`, `training_benchmark.py`, and `training_cache.py` handle hardware settings, timing, and preprocessing caches.
- `adapter_scope.py` controls trainable LoRA scope; `model.py` loads models.
- `job_packaging.py` includes package sources in exported NVFlare jobs.
- `fusion_splits.py` validates patient identity and actual client placement. The
  `scripts/check_fusion_splits.py` entry point delegates to this installed module.
- `methylation/` is also a resource package: Python preparation and Ridge evaluation
  resolve its R scripts through `importlib.resources`, including in wheel installs.

The gold/silver weighted workflow supports centralized student training and the
dedicated [silver federated queue](experiments/silver_federated.md): IID FedAvg,
skew FedAvg, and skew FedLC. The silver discount is applied in the local loss;
server aggregation remains record-count weighted. This does not imply support for
every possible federated algorithm. The queue simulates sites on one VM.

Use the [evaluation guide](EVALUATION.md) for separate validation/test candidate
scoring and the [testing guide](TESTING.md) for CPU, R, and wheel checks.

## Installation and migration

Install the appropriate CPU/CUDA dependencies, then run:

```bash
python -m pip install -e . --no-deps
python train/centralized.py --help
python train/federated.py --help
python inference/medgemma.py --help
```

Root Python entry points have moved. See [entrypoint_migration.json](entrypoint_migration.json).
Historical copied commands can use `python scripts/legacy_entrypoint.py OLD_FILENAME.py ...`.
Use the [VM runbook](../pipelines/medgemma_student/VM_DNANEXUS.md) for the current deployment.

All committed documentation must be English. Chinese notes may remain in ignored local files. Run `python3 scripts/check_english_docs.py` before publishing.
