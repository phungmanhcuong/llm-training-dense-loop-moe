# Dense, looped and mixture-of-experts transformers on a chain-of-steps task

<a href="https://github.com/phungmanhcuong/llm-training-dense-loop-moe/actions/workflows/tests.yml"><img src="https://github.com/phungmanhcuong/llm-training-dense-loop-moe/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<img src="https://img.shields.io/badge/python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.10 | 3.12">
<img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0">

Code, training logs, results and two trained models from one study:
**how do you get a small transformer to follow a long chain of steps?**

The task is a puzzle with exact answers. The model reads a chain of 2 to 16 shuffles
(permutations of 5 items) and must name the shuffle you get by doing them all in order: one
of 120 answers. Short chains are easy. Long chains need many steps done right in a row, which
is what makes the task a clean test of depth.

Three model families share one trainer:

| Family | What it is |
|---|---|
| **Dense** | an ordinary stack of transformer layers |
| **Looped** | the same stack run several times, so it computes deeper with the same parameters |
| **Mixture-of-experts (MoE)** | some feed-forward layers split into several *experts*; a router picks 2 for each token |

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
Every number there is rebuilt by one script from the logs and run reports in [`results/`](results/).

## Quick start

```bash
pip install torch pytest                               # a CPU is enough for this section
python3 src/make_dataset.py data/dataset_ladder_v2     # builds train.jsonl (19 MB); checks the shipped test split
python3 -m pytest                                      # a few seconds
```

Train a tiny looped model on the CPU (about 15 seconds). This only checks that everything
runs: a model this small and this short stays at the guessing level.

```bash
python3 src/train_loop.py --fresh --data data/dataset_ladder_v2 \
    --layers 2 --loops 2 --d 64 --dff 128 --heads 2 --pos rope \
    --steps 300 --batch 64 --every 100 --dev cpu --no-amp --no-compile --no-fused --no-bucket \
    --ckpt_dir runs/tiny --out runs/tiny.json
```

Use `--loops 1` for a dense model, or `src/train_moe.py` with `--experts 4 --topk 2` for an
MoE model. The full-size runs used one NVIDIA L4 GPU each; see [docs/method.md](docs/method.md).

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
folder says how. The `scores.json` files in release v0.1.0 count 1,152 more
"parameters": the fixed rotary-position tables, which are not trained weights. *L\** is the longest chain length solved at 95% or better, together with
every shorter tested length.

## What is in this repo

| Path | What it holds |
|---|---|
| `src/trainer_core.py` | the training loop, data loading, warm start and checkpoints, shared by all three families |
| `src/model.py` | the transformer: attention block, rotary positions, looped forward pass |
| `src/cli.py` | the trainer's command-line flags and the checks on their values |
| `src/evaluation.py` | accuracy per chain length on the test split, and the router diagnostics |
| `src/provenance.py` | file and settings hashes; the list of source files a run records |
| `src/train_loop.py` | dense and looped models (`--loops 1` is dense) |
| `src/train_moe.py`, `src/moe_block.py` | MoE models and the MoE layer: router, experts, balance losses |
| `src/make_dataset.py` | builds the dataset; a fixed random seed gives the same bytes every time |
| `src/score_model.py` | scores a saved checkpoint or a release model |
| `data/dataset_ladder_v2/` | the test split and the dataset settings (`train.jsonl` is built locally) |
| `results/` | the training logs and histories behind every number; `SOURCES.md` names each original file |
| `scripts/` | `make_report.py` builds the results page and charts; `export_release.py` packs a model |
| `docs/` | [results](docs/results.md), [method](docs/method.md), [lessons](docs/lessons.md) |
| `tests/` | unit tests, run on every push |

## Limits

- One small synthetic task. The results may not carry over to language models.
- Most fair tests are a single run per side, and section 5 of the results shows how much one
  recipe can vary from seed to seed.
- Some evidence is lost. The looped K2 model and the largest MoE models were kept in a cloud
  storage bucket that no longer exists; their numbers come from the run reports and logs.

## License

[Apache-2.0](LICENSE).
