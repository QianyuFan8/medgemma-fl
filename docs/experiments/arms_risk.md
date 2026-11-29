# Exploratory clinical-risk transfer to ARMS

Train on observed clinical **High versus Low** labels in ERMS/Spindle, then score
unlabeled ARMS. This is a new endpoint and a cross-subtype transfer experiment.
ARMS labels are unavailable, so the output cannot establish ARMS accuracy or
clinical validity. The S4 `binary risk` and AI-predicted risk fields are different
variables and are never silently substituted for clinical `Risk`.

## Model and compute choice

Start with two CPU classifiers: full raw CpG measurements with training-fold
variance selection and L2 logistic regression; or mean-pooled frozen H-Optimus-1
tile embeddings with the same regularized classifier. Neither requires MedGemma,
NVFLARE, GPU fine-tuning or new supervised ABMIL weights. These are economical
initial baselines, not models already proven best for this endpoint.

Default choices are fixed before looking at results: CpG top-k 1,000, C=0.1,
class-balanced loss, threshold 0.5, five repeated stratified patient CV runs with
at most four folds (limited by minority-class count). There is no hyperparameter
search. Do not pick settings using these OOF scores and then present the same
OOF estimate as unbiased; comparisons/tuning would require nested CV. A minimum
of two source patients per class permits only a feasibility run, not a claim of
reliable generalization. High-score outputs are uncalibrated classifier scores.

With a 100-compute-unit Colab allocation, use a CPU runtime for preparation,
classification and UMAP. Use a GPU only if frozen image features are missing.
Prioritize missing **training** slides before expanding ARMS coverage; process
one slide first, check actual runtime and Colab's unit meter, then decide the
batch size. There is no promised GPU model or fixed unit-to-hour conversion:
[Colab availability and limits](https://research.google.com/colaboratory/faq.html).

The [Colab notebook](../../notebooks/arms_risk_exploration.ipynb) accepts the private
local handoff bundle and full raw beta inputs. If the bundle includes a full-probe
CpG cache, the notebook verifies its content hashes and cohort identity and
reuses it without requiring another raw-matrix upload. Feature selection still
happens inside each training fold. Its optional image-encoding step
is disabled initially. Existing pooled vectors can be combined with newly
encoded bags, without uploading every historical H5 file again.

## Data contract

- `prepare` reads the original COMET mapping, methylation metadata, S4 St Jude
  sheet and saved DNAnexus inventory. Patient identity is trimmed `UID.Subject`;
  only patient-tumor specimens are eligible. Unknown or Intermediate risk is
  excluded from training. Every ARMS target has an empty ground-truth label.
- Conflicting identities, slide ownership, risk labels or subtype scope require
  review and exclude that patient. ERMS/Spindle disagreements between S4 and
  COMET are retained as flags because both are source subtypes. Metadata-only
  records without a COMET mapping are exported separately for review.
- For each modality, select one sample per patient, preferring diagnostic and
  untreated records, then ascending COMET sample number. Source modality data
  must be on a sample with the observed label; do not transfer risk to another
  sample simply because it has an image. Treatment/presentation are recorded,
  not used as predictors. A treated source specimen may remain if no untreated
  eligible specimen exists; interpret this confound and consider a predefined
  untreated sensitivity analysis if sample counts allow.
- CpG availability in the manifest means PASS metadata, not proof of accessible
  beta values. `cache-cpg` requires the full raw `.Ave_Beta` columns and embedded
  or separate detection-p columns; it retains all raw CpGs and applies only
  measurement QC. Missing arrays or excessive missingness stop the run. The
  existing fusion-selected CpG export is not an acceptable substitute.
- H&E availability means a mapped filename in the dated inventory, not image
  QC. `cache-he` verifies H-Optimus-1/bioptimus metadata and finite tile features,
  then averages all saved tiles. It never reads supervised ABMIL weights.
- Missing training features stop fitting. Partial ARMS coverage is allowed and
  explicitly recorded. Do not silently reduce the source cohort to whichever
  feature files happen to be downloaded.

## Commands

```bash
python -m pip install -r requirements-risk.txt
python -m pip install -e . --no-deps

python experiments/run_arms_risk.py prepare \
  --workspace /path/to/Capstone --output /path/to/new_cohort

# Preferred initial modality: full raw CpGs, not the fusion-selected table.
python experiments/run_arms_risk.py cache-cpg \
  --cohort /path/to/new_cohort/cohort.csv \
  --beta /path/to/RMSs_beta.txt --output /path/to/new_cpg_cache
# Add --detection /path/to/detection.tsv when p-values are in a separate TSV.

# Alternative modality: existing frozen image feature bags.
python experiments/run_arms_risk.py cache-he \
  --cohort /path/to/new_cohort/cohort.csv \
  --feature-roots /path/to/hoptimus1 --output /path/to/new_he_cache
# To extend a pooled cache, use a NEW output and add --reuse-cache OLD_CACHE.

python experiments/run_arms_risk.py fit \
  --cache /path/to/new_cpg_cache --output /path/to/new_risk_run
python experiments/run_arms_risk.py plot --output /path/to/new_risk_run
```

Every run writes to a new directory. Source-file hashes and environment versions
are retained. Cache files, predictions and patient manifests remain private.
The installed equivalent is `python -m medgemma_fl.risk.cli`.

## Evaluation and presentation

1. Present a cohort/availability table first, with source High/Low counts,
   exclusions, number of ARMS patients scored, and missing modality coverage.
2. Report **source** patient-level OOF balanced accuracy, sensitivity,
   specificity, ROC AUC, average precision and confusion matrix, alongside the
   majority baseline and class prevalence. All specimens are grouped before
   CV. Repeated OOF predictions do not create additional independent patients.
3. Present three panels with identical UMAP coordinates: observed source labels
   with gray ARMS points; ARMS continuous High scores; and ARMS predicted
   High/Low at threshold 0.5. Fit UMAP without labels on the source-derived
   feature representation and transform ARMS into it. Do not fit supervised
   UMAP using predicted risk or optimize UMAP settings for apparent separation.
   This is the [documented UMAP transform workflow](https://umap-learn.readthedocs.io/en/latest/transform.html).
4. Export the ARMS score table, fold-model score range and fraction of fold
   models predicting High. These measure sensitivity to source splits, not a
   confidence interval or calibrated certainty. Nearest-source-distance flags
   are only descriptive support diagnostics in a tiny source cohort.
5. Source validation does not establish performance after transfer to ARMS.
   UMAP separation may reflect subtype or other features; coloring points by a
   model's own predictions is not independent validation. With both modalities,
   compare predictions on shared patients but do not call agreement accuracy.

Core outputs are `source_oof_predictions.csv`, `arms_predictions.csv`,
`results.json`, `risk_umap.pdf`, `risk_umap.png`, and `umap_coordinates.csv`.
`results.json` deliberately records `arms_performance: null`.

## Tests

```bash
python -m unittest discover -s tests -p 'test_risk*.py' -v
```

Synthetic checks cover endpoint separation, patient conflicts, no cross-sample
label transfer, raw detection QC, frozen pooling, missing source assets, cache
integrity, source-only feature fitting, target isolation and real UMAP export.
Feature selection/imputation/scaling stay inside each training fold, following
[scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

## Overlay predictions on the original full-cohort UMAP

For the report-style view, use `UMAP/explore_arms_risk.py`. This composes the
existing `UMAP/umap_patient_tumor_subtype.py` instead of fitting a new map on the
small risk-training cohort. The `refit` command runs the historical EDA from raw
beta with explicit file paths, records input/code hashes and package versions,
and writes a new directory. It retains the original algorithm: patient-tumor
arrays, subtype groups with at least 10 arrays, top 5% variance features with
95% coverage, median imputation, Euclidean UMAP, 15 neighbors, min_dist 0.1 and
seed 42. This historical beta-only EDA does not apply the risk classifier's
detection-p masking or fold-specific 1,000-CpG selection.

```bash
python UMAP/explore_arms_risk.py refit \
  --data-dir /path/to/Capstone \
  --labels /path/to/Capstone/COMET_RMS.xlsx \
  --risk '/path/to/Capstone/COMET JCO Table S4 REV.xlsx' \
  --output /path/to/new_original_umap

python UMAP/explore_arms_risk.py overlay \
  --coordinates /path/to/original/comet_patient_tumor_umap_risk.csv \
  --cp-grid /path/to/original/comet_patient_tumor_top5pct_cpgs.csv \
  --meta /path/to/Capstone/RMSs_meta.txt \
  --cohort /path/to/reviewed_cohort/cohort.csv \
  --predictions /path/to/cpg_run/arms_predictions.csv \
  --output /path/to/new_original_overlay
```

`overlay` never fits or transforms UMAP. It preserves every supplied coordinate,
array and row order, redraws the original subtype/risk reference, and overlays
risk predictions as triangles while retaining observed labels as circles.
Green means Low, yellow means Intermediate, red means High; gray means no risk
label. The overlay includes `original_reference.png/pdf`,
`risk_prediction_overlay.png/pdf`, the joined coordinate table, counts and a
hashed receipt. Use the saved coordinate CSV from the exact historical figure
when exact geometry matters: a screenshot alone does not identify array-level
coordinates, and refits can differ across environments.

Predictions join through methylation array ID to `UID.Subject`, then to the
reviewed ARMS patient manifest. A patient's single representative-array score
is propagated to that patient's other ARMS arrays solely for display. The
export distinguishes the scored representative from these propagated points;
legends report both array and unique-patient counts. Unscored/excluded ARMS
remain gray, and predictions absent from the original map are reported without
inserting new points. Duplicate keys, unknown patients, inconsistent classes,
and attempts to overwrite observed labels stop the overlay.

The original full-cohort embedding is an exploratory visualization, not an
independent validation set. Neither its feature panel nor its coordinates are
fed into the risk classifier or used to retune scores. The earlier source-only
UMAP remains a separate diagnostic; it should not be presented as a
reproduction of the historical full-cohort figure.

### Completing H&E on Colab and comparing modalities

Use `notebooks/arms_risk_he_colab.ipynb` in a **private** notebook copy. It adds
missing frozen H-Optimus-1 bags to the verified pooled cache, prioritizing all
source patients before ARMS targets. `experiments/encode_risk_he.py` downloads
one WSI at a time from private, short-lived per-file links (or reads local SVS),
writes validated bags atomically, records hashes and timing, and resumes without
re-encoding completed slides. Download checkpoint bags after each batch. No URLs,
patient-level results, private bundles or model weights belong in this repository.
The existing `pipelines.medgemma_student.dnanexus.inventory` freezes exact cloud
IDs and sizes before preparing any links. Local `dx login` and model access are
separate from browser login; do not put credentials in notebooks or manifests.

Keep the archived feature recipe: 224 px at 0.5 microns/pixel, Bioptimus
normalization, at most 4,000 tissue tiles, seed 20261011, frozen H-Optimus-1,
mean pooling. The encoder is credited to Bioptimus; see its
[official model card and license](https://huggingface.co/bioptimus/H-optimus-1).
Do not silently substitute another encoder into the existing pooled cache.
Start with one slide and inspect the actual Colab compute-unit meter. Batch time
limits are checked between slides and cannot enforce an account-level spending
cap; leave a margin and disconnect GPU when extraction is finished.

`UMAP/explore_arms_risk.py overlay --modality he` distinguishes the reviewed
H&E sample from repeated same-patient methylation arrays. Both overlay modes
preserve the exact original coordinates and observed risk labels. The left panel
groups RMS NOS, Spindle and Unknown as gray **Other** (display only; underlying
subtype metadata is unchanged). Compare completed overlay CSVs with:

```bash
python UMAP/compare_arms_risk.py \
  --cpg-overlay /private/cpg_map/original_umap_with_predictions.csv \
  --he-overlay /private/he_map/original_umap_with_predictions.csv \
  --output /private/comparison
```

The comparison shows all available predictions for each modality and a separate
common-patient panel and patient-level agreement table. Missing H&E predictions
remain gray, never Low. Repeated arrays do not increase the patient count. Report
source OOF metrics with their different cohort sizes and High counts; they do not
establish which modality performs better on ARMS. Without ARMS risk labels,
prediction agreement is not accuracy and UMAP separation is not validation.

For Colab throughput, `encode_risk_he.py` also accepts `--batch-size` and
`--num-workers`. Begin conservatively (4 and 0), then increase after checking
actual GPU memory and runtime. These settings are recorded in every bag receipt;
the encoder, tile sampling, resolution, and normalization remain fixed. Progress
is printed every approximately 500 tiles.

### Paired source-modality comparison

The primary CpG and H&E runs can have different source cohort sizes. For an
auxiliary comparison on identical labeled patients and identical CV splits, run:

```bash
PYTHONPATH=src python experiments/compare_risk_source_modalities.py \
  --cpg-cache /private/cpg_cache --he-cache /private/he_complete_cache \
  --output /private/paired_source_comparison
```

This intersects the observed source patients, verifies labels, fixes the row order,
and asserts identical patient/fold assignments across modalities. It retains the
predeclared hyperparameters and excludes ARMS from fitting and evaluation. It does
not replace the primary ARMS predictions. Few High patients still prevent a strong
claim of one modality's superiority.
