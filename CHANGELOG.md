# Changelog

## Unreleased

Docs:

- New: [getting started](docs/getting-started.md), a [reference](docs/reference.md) of every
  option, environment variable and output file, `CONTRIBUTING.md`, `SECURITY.md`, `NOTICE` and
  a 30-second example in `examples/quickstart/`.
- `tests/test_docs.py` checks links, the README example's output, a reference row and default
  for every option, the trainer commands in the docs, and the numbers the README quotes.
- Corrected: the test suite takes minutes, not seconds; the training split is about 20 MB; a
  numbered checkpoint is kept only at a test step that is a multiple of `--ckpt_every`.

Fixes from the first review round (Gemini found some, I found the rest; every fix has a test
that fails on the old code, or a check against the logs):

- `results/moe_16expert_seeds/seed_31337.log` also held three test rows of another run (seed
  31337000), because log files were matched by the start of their name. Rebuilt from its own
  two files; a test now checks that each seed log holds one run. No published number changes.
- Results page: "16 to 32 layers did nothing for 11,000 steps" rested on one test. The page
  now says when the lead became steady (step 9,000), computed from the data, and that the
  32-layer run slipped back after its control stopped.
- Results page: growing copies the trained layers into every second layer (it said "the
  first layers"); the speed table no longer claims two runs for K1; the answers on looping,
  experts, the learning rate and the nine seeds now state their limits.
- Method page: most runs decayed every weight, the learning rate never decayed, the K2
  command needs `--loop_norm end`, the nine-seed MoE command, and references for each method.
- `src/score_model.py` and `scripts/export_release.py` keep `--loop_norm`, `--damp` and
  `--moe_offset`. A looped model trained with `--loop_norm end` used to be scored with the
  wrong computation. Parameter counts no longer include the rotary-position tables.
- `scripts/make_report.py` refuses a log row whose L* breaks the definition in the docs.
- `src/live_control.py`: a request left from before a restart no longer hides a newer one,
  and a folder name containing ".pending." no longer breaks the rename.
- `src/make_dataset.py` refuses a folder that holds only one of the two shipped files.
- MoE runs record `decay_norms: false`, which is what their optimizer does.
- The dataset audit in `tests/test_dataset.py` now runs under pytest.

## 0.1.0 (6 December 2026)

First public release of the September 2026 study.

- The trainer for dense, looped and MoE models, with its unit tests.
- The dataset builder. It can now add the training split to the folder that ships the test
  split, after checking that the shipped files match a fresh build byte for byte.
- `src/score_model.py`: scores a saved checkpoint or a release model.
- `results/`: the training logs and histories behind every reported number, with the
  original file and its SHA-256 for each.
- `scripts/make_report.py`: builds the results page, the README table and the charts from
  `results/`; a test fails when they drift apart.
- Two trained models in the release, stored as safetensors, each with its settings and its
  test scores.
