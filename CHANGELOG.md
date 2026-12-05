# Changelog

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
