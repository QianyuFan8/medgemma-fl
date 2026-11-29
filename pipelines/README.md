# Multi-stage workflows: teacher labels and student inputs

- [Ridge teacher and silver labels](silver_labels/README_EN.md): patient splits, fold-local CpG selection, Ridge training, inference, and label provenance. This CPU workflow has its own Python/R environment and `src/` layout.
- [Gold/silver MedGemma student inputs](medgemma_student/README_EN.md): DNAnexus downloads, frozen H-Optimus features, fresh train-only ABMIL selection, Spatial16 images, and weighted input export. Its CLI prepares inputs; it does not itself fine-tune MedGemma.

`pipelines/` groups stages that must run in a defined order and exchange verified
artifacts. The teacher workflow includes model fitting to generate labels; the
student workflow includes ABMIL fitting to select images. MedGemma training is
launched afterward through `train/centralized.py` or `train/federated.py`.

```text
Raw CpG beta + reviewed patient split
  -> silver_labels: QC -> fold-local CpG selection -> Ridge teachers -> silver labels
  -> frozen panel + selected beta values + label provenance
       + WSI / pretrained feature bags
  -> medgemma_student: plan -> embeddings -> fresh ABMIL -> Spatial16 -> export
  -> train/centralized.py                       (one student training run)
     or experiments/run_silver_federated.py     (three federated configurations)
  -> inference/                                (validation and held-out test scoring)
```

The dedicated silver federated queue lives in
[`experiments/`](../experiments/README.md), which schedules comparisons using the
training code. Thus this folder is not a container for every silver or federated
training command. [`data_preprocessing/`](../data_preprocessing/README.md) indexes
individual preparation tools for both images and methylation; the
[CpG walkthrough](../docs/METHYLATION_PREPROCESSING.md) explains why learned
selection remains inside teacher cross-validation.

MedGemma CLI entry points live in `train/` and `inference/`. Shared implementations
live in `src/medgemma_fl/`. Both methylation and image preprocessing are indexed
under `data_preprocessing/`.
