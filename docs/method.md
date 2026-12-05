# Method

## The task

There are 120 ways to shuffle 5 items. Each shuffle is one token. The model reads a chain of
shuffles followed by `=`, and must name the single shuffle you get by doing them all in
order:

```text
p1 p2 p3 ... pL =   ->   the product p1 · p2 · ... · pL   (one of 120 answers)
```

The order matters, because shuffles do not commute. So the model has to work through the
chain step by step, and a longer chain needs more steps.

| Chain length | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Training rows | 100,000 | 80,000 | 60,000 | 48,000 | 40,000 | 32,000 | 20,000 | 12,000 | 8,000 |
| Test rows | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |

- Test chains never appear in training. At length 2 there are only 12,000 different training
  chains, each repeated about 8 times.
- Guessing scores 1 in 120 (0.8%); the loss of a guess is ln 120 = 4.79.
- `src/make_dataset.py` builds the data with a fixed random seed (20260905), so every build
  gives the same bytes. The repository ships the test split; the 19 MB training split is
  built on your machine and checked against the shipped files.

**L\*** is the longest tested chain length that the model solves at 95% or better, together
with every shorter tested length.

## The three model families

All models use the same block: a pre-norm transformer layer with width 256, 4 attention
heads, a feed-forward layer of width 1,024, causal attention, and rotary positions (two early
8-layer runs used learned positions). The vocabulary has 122 tokens: the 120 shuffles, `=`
and padding.

| Family | How it works | Settings |
|---|---|---|
| **Dense** | N different layers, run once | `--layers N --loops 1` |
| **Looped** | the same N layers run K times: depth N × K, parameters of N | `--layers N --loops K` |
| **MoE** | in every second layer, the feed-forward part becomes E experts of the same size; a small router picks the best 2 for each token and mixes their outputs | `--experts E --topk 2 --moe_every 2` |

MoE models get two extra loss terms: one keeps the experts evenly used (`--aux_alpha`), one
keeps the router's scores small (`--z_beta`).

## Growing a model instead of starting over

Most large models in this study were *grown* from a smaller trained model. Growing keeps
everything the small model learned:

- **More layers.** The trained layers are copied into every second layer of a model twice as
  deep. The new layers in between start with their output weights at zero, so they pass
  their input through unchanged. The grown model starts with exactly the small model's
  answers (checked: a difference of 0).
- **Experts.** A dense feed-forward layer is copied into every expert. Whichever 2 experts the
  router picks, the output is the same as before, so the grown MoE model also starts with
  the dense model's answers.

The optimizer starts fresh after growing, so every fair test in the results gives its control
a fresh optimizer too. The growth scripts were written for an older checkpoint format and are
not part of this repository; the logs in `results/` record each growth step.

## Training settings of the main runs

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 1.0 (1-D weights and routers are not decayed) |
| Batch | 512 rows |
| Learning rate | 3.8e-4 unless the results say otherwise (1.9e-4 and 7.6e-5 were also used) |
| Warm-up | 500 steps |
| Gradient clipping | 5.0 |
| MoE extra losses | `--aux_alpha 0.1 --z_beta 0.001` |
| Precision | bfloat16 on the GPU |
| Testing | all 9,000 test rows, every 1,000 steps |
| Hardware | one NVIDIA L4 GPU (24 GB) per run, in the cloud |

The trainer's built-in defaults are different (for example batch 32), so pass every setting.

## Running a full-size model

Plain 8-layer model, as in K1 (about 24 ms per step on one L4, so 450,000 steps take about 3
hours):

```bash
python3 src/train_loop.py --fresh --data data/dataset_ladder_v2 \
    --layers 8 --loops 1 --d 256 --dff 1024 --heads 4 --pos rope \
    --batch 512 --lr 3.8e-4 --wd 1.0 --warmup 500 --every 1000 --steps 600000 \
    --ckpt_dir runs/k1 --out runs/k1.json
```

- Looped, as in K2: change `--loops 1` to `--loops 2`.
- MoE: use `src/train_moe.py` and add `--experts 16 --topk 2 --moe_every 2 --aux_alpha 0.1 --z_beta 0.001`.
- On a computer without a GPU, add `--dev cpu --no-amp --no-compile --no-fused`. Expect it to
  be far too slow for a full run.

The trainer writes a checkpoint every `--ckpt_every` steps and can continue with `--resume`.
It also writes `--out` (a JSON history with one row per test) and refuses to resume when the
code or the data changed since the checkpoint was made.
