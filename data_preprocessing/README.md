# Data preprocessing: methylation and histology

Preprocessing covers **both modalities**: raw CpG beta measurements become a
frozen CpG panel and patient text; WSI become selected image inputs. This directory
contains individual preparation entry points. The multi-stage teacher and student
workflows live in [`pipelines/`](../pipelines/README.md).

## Choose the preparation path

| Task | Entry point or implementation | What it produces |
|---|---|---|
| Current silver workflow: raw beta QC, 1,000-CpG selection and teacher fitting | [`pipelines/silver_labels/run.sh`](../pipelines/silver_labels/run.sh) | Frozen teacher panel, imputed beta table, silver labels and provenance |
| Inspect the current CpG selection algorithm | [`features/selection.py`](../pipelines/silver_labels/src/ridge_teacher/features/selection.py) and [`features/limma_select.R`](../pipelines/silver_labels/src/ridge_teacher/features/limma_select.R) | Training-fold variance or LIMMA rankings; see the [CpG walkthrough](../docs/METHYLATION_PREPROCESSING.md) |
| Earlier gold-only cohort: audit, select and export | [`prepare_comet_subtype.py`](prepare_comet_subtype.py), backed by [`methylation/prepare.R`](../methylation/prepare.R) | Reviewed split, top-fraction CpG panel and modality/client exports |
| WSI tissue/patch processing and frozen embeddings | [`wsi_embed.py`](wsi_embed.py) | Patch coordinates and feature bags |
| ABMIL and top/spatial tile selection | [`abmil_montage.py`](abmil_montage.py), [`tile_selection.py`](tile_selection.py) | Selected tile images and selection metadata |
| Current student: combine frozen CpGs with fresh Spatial16 images | [`pipelines.medgemma_student`](../pipelines/medgemma_student/README_EN.md) | Verified gold/silver multimodal MedGemma inputs |
| Prepare comparison-specific layouts | `prepare_central_diagnostics.py`, `prepare_multiimage_diagnostics.py`, `prepare_federated_tiles16.py` | Inputs for the corresponding [experiment queues](../experiments/README.md) |
| Audit inputs or plan patient folds | `inspect_prepared_cohort.py`, `audit_tile_selection.py`, `evaluate_selected_tiles.py`, `plan_fusion_cv.py` | Data/selection checks and split plans, not final MedGemma performance |

## Where the 1,000-CpG step belongs

CpG selection is feature preprocessing, but it learns from training patients.
In the current workflow it is deliberately fitted **inside the teacher's nested
cross-validation estimator**, together with imputation and scaling. Selecting a
single panel on all patients before cross-validation would leak information.
The implementation stays with that estimator; this directory provides its
discovery point rather than a second, globally fitted selector.

After teacher selection/refitting, the student consumes the fixed panel. It does
not select another 1,000 CpGs. Read [raw beta to MedGemma text](../docs/METHYLATION_PREPROCESSING.md)
for exact functions, commands, output files and the earlier gold-only procedure.

After input preparation, use [`train/`](../train/) for training and
[`inference/`](../inference/README.md) for patient-level validation/test scoring.
[`tests/`](../tests/README.md) checks the software using synthetic fixtures.
