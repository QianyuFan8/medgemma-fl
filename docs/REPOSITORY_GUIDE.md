# Repository and code guide

## Entry points and implementations

Public CLI wrappers call the installed `medgemma_fl` package; they do not duplicate training logic.

| Directory | Purpose |
|---|---|
| `train/` | Centralized training, federated job creation, and client training entry points |
| `inference/` | Patient-level validation/test scoring, thresholding, and summaries |
| `src/medgemma_fl/` | Models, LoRA, loss functions, DDP, and shared implementations |
| `data_preprocessing/` | Image and methylation cohort/input preparation; current teacher CpG selection lives inside its CV pipeline |
| `pipelines/silver_labels/` | Patient splits, subtype policy, fold-local CpG selection, and Ridge teacher |
| `pipelines/medgemma_student/` | Ordered DX/ABMIL/spatial16 workflow and weighted input export; MedGemma training runs through `train/` |
| `experiments/` | Predefined comparison/run queues, including current silver federation and earlier ablations |
| `scripts/` | Launchers, hardware benchmarks, checks, and private bundle construction |
| `tests/` | Software unit/regression/integration tests, not the held-out patient test cohort |
| `docs/` | English documentation and entry-point migration map |
| `methylation/` | Earlier R-based preprocessing and Ridge code |
| `UMAP/` | Exploratory analysis code; generated results remain local |
| `assets/` | Documentation illustrations |

`data/`, `runs/`, `logs/`, private inputs, weights, and backups are not source code and must not be committed.

## Methylation preprocessing: raw beta to a frozen CpG panel

The current 1,000-CpG step is documented in the
[Ridge teacher statistical procedure](../pipelines/silver_labels/README_EN.md#statistical-procedure).
It selects probe IDs, so each patient uses beta values at the same ordered probes
in the final panel. Raw measurement QC is in `ridge_teacher/data/cache.py`;
[`features/selection.py`](../pipelines/silver_labels/src/ridge_teacher/features/selection.py)
and its adjacent `limma_select.R` implement variance/LIMMA selection.
[`train/search.py`](../pipelines/silver_labels/src/ridge_teacher/train/search.py)
fits selection, median imputation and scaling inside the teacher's nested CV,
using training patients only. This is preprocessing, but it must stay inside CV
rather than selecting a panel globally before splitting.

After final teacher refitting, `runner.py::export_panel` exports the fixed panel
as `silver/paired_selected_cpg_beta_imputed.csv` with `panel_provenance.json`.
The student workflow verifies exactly 1,000 probes and reuses the imputed beta
values as CpG text; it does not reselect probes or use Ridge-standardized z-scores.
The earlier `data_preprocessing/prepare_comet_subtype.py prepare` command calls
`methylation/prepare.R` with a top-fraction rule (default 0.1%), so that older
panel is not necessarily 1,000 probes. Keep the two experiment protocols distinct.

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
