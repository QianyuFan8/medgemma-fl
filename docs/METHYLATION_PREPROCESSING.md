# From raw beta measurements to MedGemma CpG text

The 1,000-CpG selection step is implemented in this repository. Its existing
protocol is documented in the [Ridge teacher handoff](../pipelines/silver_labels/README_EN.md#statistical-procedure).
This walkthrough connects that protocol to the source and downstream student.

Selecting 1,000 CpGs means selecting **probe IDs**, not choosing 1,000 unrelated
beta cells. Every patient is represented by beta values at the same ordered
probes in the final panel. Cross-validation folds can select different panels;
the final teacher refit supplies the panel used by the student.

## Current gold/silver workflow

| Stage | Source | Fitting scope and output |
|---|---|---|
| Raw measurement QC and cache | [`data/cache.py`](../pipelines/silver_labels/src/ridge_teacher/data/cache.py), `main()` | Read `TargetID` and `<Sentrix_ID>.Ave_Beta`; validate detection p-values and beta ranges. Cache all retained CpG IDs in `cpg_ids.txt` and patient-by-probe values in `beta.npy`. No global variance ranking, imputation, scaling or LIMMA. |
| Select probes | [`features/selection.py`](../pipelines/silver_labels/src/ridge_teacher/features/selection.py), `FoldCpGSelector.fit()` / `LimmaCpGSelector.fit()` | Training-fold coverage filtering followed by variance or LIMMA ranking. `top_k=1000` by default. |
| Compute LIMMA statistics | [`features/limma_select.R`](../pipelines/silver_labels/src/ridge_teacher/features/limma_select.R) | Training-fold beta values become M-values for the fusion-status association model. Rank by raw p-value with deterministic ties; no predictive-panel FDR cutoff. |
| Fit selection, imputation and scaling within CV | [`train/search.py`](../pipelines/silver_labels/src/ridge_teacher/train/search.py), `make_search()` | scikit-learn pipeline: CpG selector, training-median imputer, StandardScaler, L2 logistic regression. Three inner folds tune Ridge C. Ridge receives standardized beta values, including with LIMMA selection. |
| Outer CV and final refit | [`train/fit.py`](../pipelines/silver_labels/src/ridge_teacher/train/fit.py), `fit()` | Five outer folds use only teacher-training patients; final refit uses all teacher-training patients. Write `teacher.joblib`, `selected_cpgs.txt`, `teacher_oof.csv` and `fit_report.json`. |
| Select the teacher and export student betas | [`runner.py`](../pipelines/silver_labels/src/ridge_teacher/runner.py), `main()` / `export_panel()` | Choose by nested OOF balanced accuracy, then AUC, with LIMMA as tie-break. Apply the final selector and training-median imputer to paired patients. Export **unscaled beta values**, not Ridge z-scores. |
| Freeze student inputs | [`plan.py`](../pipelines/medgemma_student/plan.py) and [`inputs.py`](../pipelines/medgemma_student/inputs.py) | Verify panel provenance and exactly 1,000 unique probes; combine beta values with Spatial16 images and split/label weights. |
| Format the model prompt | [`subtype_utils.py`](../src/medgemma_fl/subtype_utils.py), `make_subtype_record()` | Serialize ordered probe IDs and beta values as CpG text. The student export converts the image container into a 16-image input record; the CpG text appears once per patient. |

`top_k` is a requested maximum: selectors may return fewer probes if too few pass
QC. The current student rejects a panel that does not contain exactly 1,000
unique probes; it does not pad or silently accept a smaller panel.

The v4 protocol fits the teacher on 108 training patients and excludes all 40
gold validation/test patients from selection and fitting. Holdout features are
transformed with the frozen training-derived panel and imputer. They may appear
in the exported beta table with split assignments, but must not be included in
training. The selected teacher's OOF score is exploratory after selector
comparison; it is not an unbiased final estimate of the selected procedure.

## Commands and files to inspect

From the repository root, with the private reviewed cohort supplied separately:

```bash
bash pipelines/silver_labels/run.sh --help
bash pipelines/silver_labels/run.sh \
  --data-dir /absolute/path/COMET_RMS_Data \
  --cohort /absolute/path/reviewed_cohort \
  --out /absolute/path/new_teacher_output \
  --top-k 1000 --selector both
```

The launcher provisions its own Python/R environment. Append `--preflight-only`
to check raw inputs without fitting. See the handoff for required files and
detection-p inputs; test scoring requires the explicit `--include-test` option
after analysis choices are fixed.

In the output directory, inspect:

- `teacher_selection.json`: selected method and selection rule.
- `<selected_method>/teacher/selected_cpgs.txt`: ordered final probe panel.
- `<selected_method>/teacher/selected_cpg_statistics.tsv`: LIMMA statistics when
  the selected method is LIMMA.
- `silver/paired_selected_cpg_beta_imputed.csv`: patient IDs, split assignments
  and selected beta values, rounded to six decimals for export.
- `silver/panel_provenance.json`: teacher/cohort hashes and transformation scope.

The next stage is `python -m pipelines.medgemma_student --help`; follow its
[runbook](../pipelines/medgemma_student/VM_DNANEXUS.md) for the private paths.
That workflow verifies and reuses the returned panel; it does not rerun LIMMA.

## Earlier gold-only preparation is a different protocol

[`data_preprocessing/prepare_comet_subtype.py`](../data_preprocessing/prepare_comet_subtype.py)
already exposes methylation preprocessing through its `audit`, `prepare`, and
`export` subcommands. The installed Python implementation calls the packaged
[`methylation/prepare.R`](../methylation/prepare.R) resource for training-only
LIMMA selection.

```bash
python data_preprocessing/prepare_comet_subtype.py prepare --help
```

Its `prepare` command defaults to `--top-fraction 0.001` (top 0.1%), so the panel
size depends on the eligible probe universe. It does **not** specify a fixed
1,000-CpG panel. Use the saved `features.tsv`, `selected_cpgs.tsv` and
`selection_summary.json` to identify the exact panel in a historical run. When
using this older command for cross-validation, rerun preparation within each
training fold using the corresponding reviewed split.

Both paths perform methylation preprocessing. They retain separate code because
they encode different experiment protocols, fitting scopes and output contracts.
Do not substitute one panel for the other when comparing archived results.
