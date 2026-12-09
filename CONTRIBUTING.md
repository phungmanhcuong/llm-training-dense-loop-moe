# Contributing

Thanks for helping. Bug reports with a failing test are the most useful thing you can send.

## Set up

```bash
git clone https://github.com/phungmanhcuong/llm-training-dense-loop-moe
cd llm-training-dense-loop-moe
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pytest pytest-cov ruff safetensors numpy matplotlib
python3 src/make_dataset.py data/dataset_ladder_v2     # the tests need train.jsonl
```

## Check your change

```bash
ruff check .                                           # lint
python3 -m pytest                                      # unit tests, tiny training runs, docs checks
```

CI runs the same on Python 3.10 and 3.12, then trains one tiny model of each family and scores
one. A second workflow runs the tests with coverage on Python 3.13 for SonarQube.

## Rules for changes

- **Test first.** A fix or feature comes with a test that fails without it. Say in the pull
  request what the test showed before the change.
- **Keep the maths still.** A change to the model, the data or the training step must give
  the same final weights for a short seeded run, unless the change is meant to alter them.
  Say which, and show the check.
- **Keep the history readable.** A run records the SHA-256 of its source files; a change to
  any of them stops older checkpoints from being resumed. That is on purpose.

## Docs

`docs/results.md`, the results table in `README.md` (between the `results` markers) and the
charts in `docs/assets/` are generated from `results/`. Do not edit them by hand. After a
change to `results/` or `scripts/make_report.py`, run:

```bash
python3 scripts/make_report.py                         # needs matplotlib for the charts
```

`tests/test_report.py` fails when they are out of date. `tests/test_docs.py` fails when a link
is broken, the README example no longer prints what the README shows, or an option or
environment variable is missing from [docs/reference.md](docs/reference.md).
