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
