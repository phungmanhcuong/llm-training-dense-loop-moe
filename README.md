# Dense, looped and mixture-of-experts transformers on a chain-of-steps task

<p>
  <a href="https://github.com/phungmanhcuong/llm-training-dense-loop-moe/actions/workflows/tests.yml"><img src="https://github.com/phungmanhcuong/llm-training-dense-loop-moe/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white" alt="Python 3.10 | 3.12 | 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
</p>

---

Code, training logs, results and two trained models from one study:
**how do you get a small transformer to follow a long chain of steps?**

The model reads a chain of 2 to 16 shuffles of 5 items and must name the shuffle you get by
doing them all in order: one of 120 answers. Long chains need many steps done right in a row,
so the task is a clean test of depth. Three model families share one trainer.

```bash
pip install torch pytest
python3 src/make_dataset.py data/dataset_ladder_v2     # builds train.jsonl; checks the shipped test split
python3 examples/quickstart/quickstart.py              # the task and the three families, no training
```

## Highlights

| | |
|---|---|
| **Three families, one trainer** | Dense, looped (the same layers run several times) and mixture-of-experts (MoE) models |
| **An exact task** | Every answer is right or wrong; a fixed seed builds the same dataset bytes every time |
| **Fair tests** | Most comparisons change one thing only and start from the same weights |
| **Numbers you can rebuild** | One script rebuilds the results page from the logs in `results/`; a test fails when they drift |
| **Runs you can trust** | A resumed run refuses changed code, data or settings; every run records its hashes |
| **Two trained models** | Released as safetensors with their settings and test scores |

## Results at a glance

<!-- results:start -->
| Question | Answer | Details |
|---|---|---|
| Does running the same 8 layers twice help? | **Yes, in one test.** Same 6.3M parameters and learning rate: best L\* 3 plain, 6 looped | [results 1](docs/results.md#1-running-the-same-layers-twice) |
| Do more layers help? | **Yes, up to a point.** Grown from 8 to 16 layers: L\* 5 vs 2 after 50,000 steps. From 16 to 32: a smaller gain, steady only from step 9,000 | [results 2](docs/results.md#2-more-layers) |
| Does a lower learning rate help? | **Yes, a lot, and it costs nothing.** 16 layers at 20% of the rate: L\* 8 within 3,000 steps (6 later), against 5 at the full rate | [results 3](docs/results.md#3-a-lower-learning-rate) |
| Do experts (MoE) help? | **No gain seen** (one run each). Trained the same way, dense and MoE both peak at L\* 8 and end level | [results 4](docs/results.md#4-dense-vs-mixture-of-experts) |
| Is one training run enough? | **No.** One MoE recipe, 9 seeds: L\* from 0 to 12. Of the 8 full runs, 6 learned and 2 never did; 1 log stops early | [results 5](docs/results.md#5-one-moe-recipe-nine-seeds) |
| Does looping save time? | **No.** It saves parameters, not compute | [results 6](docs/results.md#6-training-speed-on-one-gpu) |
<!-- results:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/k1-vs-k2-dark.svg">
  <img alt="Line chart: the looped 8-layer model beats the plain 8-layer model at every chain length from 3 up" src="docs/assets/k1-vs-k2-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dense-vs-moe-dark.svg">
  <img alt="Line chart: trained the same way, the dense and the MoE 16-layer models end up level" src="docs/assets/dense-vs-moe-light.svg" width="760">
</picture>

Every table, the controls behind each answer, and the limits: **[docs/results.md](docs/results.md)**.

## A 30-second example

No GPU, no download and no training. The example reads the first chain of the shipped test
split, works out its answer, and builds one tiny model of each family:

```bash
python3 examples/quickstart/quickstart.py
```

<!-- output: examples/quickstart/quickstart.py -->
```text
chain:  63 4 63 7 116 =
  shuffle  63 is (2, 3, 1, 4, 0)
  shuffle   4 is (0, 1, 4, 2, 3)
  shuffle  63 is (2, 3, 1, 4, 0)
  shuffle   7 is (0, 2, 1, 4, 3)
  shuffle 116 is (4, 3, 1, 0, 2)
answer: shuffle 104 (the test file says 104)

dense: 2 layers              depth 2  weights 24,704
looped: 2 layers run twice   depth 4  weights 24,704
MoE: 2 layers, 4 experts     depth 2  weights 37,408
```

Looping doubles the depth and keeps the weights. Experts add weights but not depth. To train
a tiny model on the CPU, see [getting started](docs/getting-started.md).

## How it works

```mermaid
flowchart LR
    G["src/make_dataset.py"] -->|"fixed seed"| D[("data/dataset_ladder_v2<br/>train, test, meta")]
    D --> T["src/train_loop.py · src/train_moe.py<br/>(trainer_core.run)"]
    T -->|"every --every steps"| C[("checkpoints ckpt_*.pt<br/>history --out")]
    C -->|"--resume"| T
    C --> S["src/score_model.py"]
    C --> E["scripts/export_release.py"]
    E --> R[("release folder<br/>safetensors, config, scores")]
    R --> S
    L[("results/<br/>logs and histories")] --> M["scripts/make_report.py"]
    M --> P["docs/results.md<br/>README table, charts"]
```

The trainer tests the model on all 9,000 test rows every `--every` steps, writes a checkpoint
and a JSON history, and can continue from the checkpoint. Details: [method](docs/method.md).

## Trained models

Two models are attached to the [latest release](https://github.com/phungmanhcuong/llm-training-dense-loop-moe/releases/latest):

| Model | Parameters | L\* | Accuracy at chain length 16 |
|---|---|---|---|
| `moe-32layer-8expert` | 84,198,912 | 8 | 63.4% |
| `dense-32layer` | 25,302,528 | 6 | 51.6% |

```bash
pip install safetensors
unzip moe-32layer-8expert.zip
python3 src/score_model.py moe-32layer-8expert         # prints the accuracy for each chain length
```

Both were grown from smaller trained models, not trained from scratch; `config.json` in each
folder says how. The `scores.json` files in release v0.1.0 count 1,152 more "parameters": the
fixed rotary-position tables, which are not trained weights. *L\** is the longest chain length
solved at 95% or better, together with every shorter tested length.

## Documentation

| Guide | What is in it |
|---|---|
| [Getting started](docs/getting-started.md) | Install, build the data, train and score a tiny model, resume, change a running job |
| [Reference](docs/reference.md) | Every command, option and environment variable; the files a run writes |
| [Method](docs/method.md) | The task, the three families, growing models, the settings of the main runs |
| [Results](docs/results.md) | Every table and chart, with the controls behind each answer |
| [Lessons](docs/lessons.md) | What the study taught about training small models |
| [Sources](results/SOURCES.md) | The original file behind each log and history |

## Limits

- One small synthetic task. The results may not carry over to language models.
- Most fair tests are a single run per side, and section 5 of the results shows how much one
  recipe can vary from seed to seed.
- Some evidence is lost. The looped K2 model and the largest MoE models were kept in a cloud
  storage bucket that no longer exists; their numbers come from the run reports and logs.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the
tests and how the results page is rebuilt. Changes are listed in [CHANGELOG.md](CHANGELOG.md).
Security: [SECURITY.md](SECURITY.md).

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE).
