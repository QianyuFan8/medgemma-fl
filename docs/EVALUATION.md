# Validation and test scoring

These are research evaluations on patient splits. The repository's `tests/`
directory instead contains [software correctness tests](../tests/README.md).
See the [inference entry-point map](../inference/README.md) for available scorers.

Install the repository in the chosen CUDA environment first. Model access and
private prepared inputs are supplied separately. These commands score saved
adapters; they do not train, repartition patients, or refit the CpG panel.
Use a new output directory for every checkpoint/split. Local validation loss in
the trainer is not the candidate-score classification evaluation below.

## Centralized student

`DATA` is the verified one-client student export, and `CHECKPOINT` is its saved
`final.pt` or a selected epoch adapter. Set these paths explicitly in your shell.

```bash
DATA=/absolute/path/medgemma_inputs
CHECKPOINT=/absolute/path/student_vl_60epochs/final.pt
EVAL=/absolute/path/new_evaluation_directory

CUDA_VISIBLE_DEVICES=0 python inference/medgemma.py medgemma \
  --data-dir "$DATA" --model-path "$CHECKPOINT" \
  --output "$EVAL/validation" --split validation \
  --max-seq-length 32768 --prediction-source option_scores --skip-generation
```

After fixing the checkpoint and scoring rule, evaluate that same checkpoint on test:

```bash
CUDA_VISIBLE_DEVICES=0 python inference/medgemma.py medgemma \
  --data-dir "$DATA" --model-path "$CHECKPOINT" \
  --output "$EVAL/test" --split test \
  --max-seq-length 32768 --prediction-source option_scores --skip-generation
```

The checkpoint loader recognizes the stored adapter scope; language-only adapters
still receive multimodal input. The exported `predictions.csv` contains candidate
scores. In `evaluation.json`, use `metrics.patient_level_score_0_5` for the canonical
patient summary: average record-level POS probabilities first, then threshold at
0.5. Do not substitute record-level metrics when patients have repeated specimens.

## Federated student

Use the export for the corresponding partition and the post-aggregation adapter
plus its adjacent `.json` metadata. Do not substitute a centralized checkpoint in
this command; metadata and hashes are checked. Example for IID FedAvg:

```bash
FL_DATA=/absolute/path/federated_student_inputs
RUN_OUTPUT=/absolute/path/silver_federated_run
EVAL=/absolute/path/new_federated_evaluation
CHECKPOINT="$RUN_OUTPUT/iid_fedavg/global_checkpoints/round-060.pt"

CUDA_VISIBLE_DEVICES=0 python inference/federated.py \
  --data "$FL_DATA/iid" --checkpoint "$CHECKPOINT" --scope lora-only \
  --output "$EVAL/validation" --split validation

# Run after the checkpoint/threshold decision is locked.
CUDA_VISIBLE_DEVICES=0 python inference/federated.py \
  --data "$FL_DATA/iid" --checkpoint "$CHECKPOINT" --scope lora-only \
  --output "$EVAL/test" --split test
```

For either skew experiment, use `$FL_DATA/skew08` with its matching run directory.
The dedicated weighted queue trains vision + language LoRA (`lora-only`). Global
scoring uses one GPU even when clients trained with DDP. Its `evaluation.json`
stores patient-level metrics directly under `metrics`.

## Interpretation and portability

Report positive-class definition, patient count, checkpoint, fixed threshold,
accuracy, balanced accuracy, ROC AUC and average precision. If using validation
to select checkpoints or a threshold, preserve that decision before viewing test
results; the default examples above retain threshold 0.5. Silver labels belong to
training, while both holdouts keep their gold labels.

From outside the checkout, the equivalent installed module entry points are
`python -m medgemma_fl.evaluation.evaluate_subtype` and
`python -m medgemma_fl.evaluation.evaluate_federated_tiles16` with the same arguments.
The Python Ridge baseline mode also uses packaged R resources; it requires the
R packages listed in the testing guide. Private predictions and weights should
remain outside the public repository.
