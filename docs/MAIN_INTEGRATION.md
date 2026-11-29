# Main-line integration and review scope

The project now targets RMS fusion-status prediction with H&E and methylation,
centralized and simulated federated training, and a gold/silver-label extension.
This integration proposes making that workflow the repository's main entry point.
It does not claim new GPU experiments or change the archived research results.

## Why an integration branch was needed

At review on 2026-11-29, the heads were:

- Previous `main`: `cfe472cf896dde56d4cae841cf0f273a3eb48b08`.
- Fusion branch: `4f8ca00a106a2555927a5a399f4563b17047ddcf`.

GitHub reported no common ancestor, and a full local history check agreed. The
histories contain 12 main-only and 58 fusion-only commits. Their earliest commits
have the same tree, author, time, and message, but different commit objects:
`5fd858f` retains a signature while `a41f5b2` does not. Their different IDs propagate
through their descendants. This is consistent with a rewritten history; it does
not establish who rewrote it or why. Ordinary file deletion or README edits do not
by themselves disconnect ancestry. The behind/ahead counts measure commit
reachability, not the number of missing features.

The integration branch starts from the existing main head and explicitly merges
the fusion history (including the packaging/CI fixes) with
`--allow-unrelated-histories`. Both histories remain reachable. This creates an
ordinary main-to-integration PR without force-pushing or replacing main's history.
Creating this branch does not merge the PR into main.

## Content reconciliation

- README now describes the fusion task and links the data, training, silver,
  evaluation, and testing workflows. The previous baseline remains accessible in
  the preserved main history.
- The existing LICENSE is unchanged.
- `target_data/` remains absent and is explicitly ignored; the deleted dataset is
  not restored in the integrated source tree.
- Main's October 19 `UPDATES.md` is preserved under
  `docs/history/UPDATES_20261019.md`, marked as historical.
- The obsolete root Python scripts are retired consistently with the existing
  migration guide. Current entry points live in `train/`, `inference/`,
  `data_preprocessing/`, and `experiments/`; duplicate root training/model modules
  are not left alongside the package implementations.

## New installation fixes and checks

Patient/cohort validation now lives inside `medgemma_fl.fusion_splits`. The old
script remains a delegating CLI; runtime code no longer imports an uninstalled
`scripts` namespace. R preparation and Ridge evaluation use installed package
resources rather than repository-relative file paths. The existing algorithms,
label weights, patient grouping rules, and experiment schedules are retained.

Functional CI adds CPU/DDP regressions, an installed-wheel check from outside the
checkout, and separate R/LIMMA/Ridge/silver-teacher integration. See
[TESTING.md](TESTING.md) for commands and scope. Private inputs, weights, and
predictions are not included in this integration.
