# Contribution rules

- All documentation committed to this repository must be written in English.
- Chinese documentation may be kept locally, but must remain untracked and ignored. Do not force-add it.
- Never commit patient data, credentials, model weights, private handoff bundles, or generated experiment results.
- After staging changes, run `python3 scripts/check_english_docs.py` and inspect the staged file list before committing or pushing.
- GitHub Actions checks documentation language, CPU regressions, installed wheels,
  and R/silver-teacher integration on synthetic data. See [testing](docs/TESTING.md).
- Run the relevant regression checks before submitting a change. Tests that only
  import from the repository root do not establish installed-package portability.

Enable the local pre-commit guard after cloning:

```bash
git config core.hooksPath .githooks
```

The configured local hook checks staged document contents before creating a commit.
