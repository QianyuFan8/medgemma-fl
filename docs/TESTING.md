# Testing and installed-package checks

`tests/` means software tests, not the held-out patient test cohort. Saved-model
validation/test prediction metrics are computed through `inference/`; see
[patient-level evaluation](EVALUATION.md).

These tests use synthetic inputs, local tiny models and simulated clients. They
do not download MedGemma weights, access patient data, start a VM, or establish
CUDA performance. CPU dependencies are maintained separately from the historical
`requirements-vm.txt` environment.

## CPU regression suite

Use Python 3.12 in an isolated environment. On Linux install the CPU torch wheel
first; on macOS `requirements-test.txt` selects the native PyTorch package.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux only:
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-test.txt
python -m pip install -e . --no-deps
HF_HUB_OFFLINE=1 WANDB_MODE=disabled python -m unittest discover -s tests -v
```

The suite includes patient ownership/leakage guards, weighted gold/silver loss,
two-process CPU/Gloo synchronization, a small real TRL training comparison,
NVFLARE job export, image selection, cache behavior and CLI checks. The optional
R preparation test is skipped here and run in the separate R job below.

## Built wheel outside the checkout

```bash
python -m build --wheel
python scripts/check_wheel_install.py dist/*.whl
```

Keep one wheel in `dist/` for the command above. The check creates a temporary
environment, reuses the caller's third-party test dependencies, installs the wheel
without an editable source path, and asserts that `medgemma_fl` resolves inside
that wheel installation. It then runs from a temporary directory with isolated
Python startup: valid and tampered cohort validation, centralized/federated/silver
CLI imports, and packaged R resource checks. This catches runtime imports hidden
by running tests from the repository root. The temporary environment is removed
afterward; it does not modify the CUDA VM environment.

## R preparation, Ridge and silver teacher integration

Required R packages: `limma`, `matrixStats`, `data.table`, `jsonlite`, and `glmnet`.
On Ubuntu, the CI job installs `r-base r-bioc-limma r-cran-matrixstats
r-cran-data.table r-cran-jsonlite r-cran-glmnet`. For an existing R installation,
install CRAN packages and Bioconductor LIMMA into a library matching that runtime.

```bash
python -m unittest discover -s pipelines/silver_labels/tests -v
RUN_R_INTEGRATION=1 python -m unittest discover -s tests -p test_comet_subtype.py -v
```

When using a separate R library, set `R_LIBS_USER` for all R processes and
`R_LIBRARY` for the legacy preparation integration test. `RSCRIPT` can point the
legacy test at a specific executable. The teacher tests use an `Rscript` beside
the active Python executable when available, otherwise the one on `PATH`.
The teacher's `run.sh --self-test` can alternatively provision its supplied
Python/R environment; the legacy preparation test additionally needs the R
packages listed above.

The dedicated teacher suite exercises fold-local LIMMA fitting, nested CV,
confidence filtering, held-out patient exclusion and resume/provenance checks.
The legacy preparation integration also runs the public Ridge evaluator on
validation and test, exercising the installed R script paths.

## CI scope

`.github/workflows/tests.yml` runs the CPU/wheel job and the separate R integration
job on pushes and pull requests. `.github/workflows/english-docs.yml` retains the
documentation-language check. A green CPU/R CI run is not a new GPU experiment;
real four-GPU smoke tests and research metrics remain separate evidence.
