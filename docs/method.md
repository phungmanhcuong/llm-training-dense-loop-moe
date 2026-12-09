# Method

## The task

There are 120 ways to shuffle 5 items. Each shuffle is one token. The model reads a chain of
shuffles followed by `=`, and must name the single shuffle you get by doing them all in
order:

```text
p1 p2 p3 ... pL =   ->   the product p1 · p2 · ... · pL   (one of 120 answers)
```

The order matters, because shuffles do not commute: doing A then B is not the same as B then
A. So a longer chain needs more combining. It does not need one layer per shuffle, though:
neighbours can be combined in pairs, then pairs of pairs, so the depth needed grows only with
the logarithm of the length [8].

| Chain length | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Training rows | 100,000 | 80,000 | 60,000 | 48,000 | 40,000 | 32,000 | 20,000 | 12,000 | 8,000 |
| Test rows | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |

- Test chains never appear in training. At length 2 only 14,400 chains exist (120 × 120):
  the test split takes 1,000 of them, and the training split uses 12,000 others, each
  repeated 8 or 9 times.
- Guessing scores 1 in 120 (0.8%); the loss of a guess is ln 120 = 4.79.
- `src/make_dataset.py` builds the data with a fixed random seed (20260905), so every build
  gives the same bytes. The repository ships the test split; the 20 MB training split is
  built on your machine and checked against the shipped files.

**L\*** is the longest tested chain length that the model solves at 95% or better, together
with every shorter tested length.

## The three model families

All models use the same block: a pre-norm transformer layer with width 256, 4 attention
heads, a feed-forward layer of width 1,024, causal attention, and rotary positions [6] (one
8-layer run, `dense-8layer-run8` in the results, used learned positions instead). The
vocabulary has 122 tokens: the 120 shuffles, `=` and padding.

| Family | How it works | Settings |
|---|---|---|
| **Dense** | N different layers, run once | `--layers N --loops 1` |
| **Looped** | the same N layers run K times: depth N × K, parameters of N [7] | `--layers N --loops K` |
| **MoE** | in every second layer, the feed-forward part becomes E experts of the same size; a small router picks the best 2 for each token and mixes their outputs | `--experts E --topk 2 --moe_every 2` |

MoE models get two extra loss terms. One keeps the experts evenly used (`--aux_alpha`, the
load-balancing loss of [4]). The other keeps the router's raw scores, before the softmax,
small (`--z_beta`, the z-loss of [5]).

## Growing a model instead of starting over

Most large models in this study were *grown* from a smaller trained model. Growing keeps
everything the small model learned:

- **More layers [1, 2].** The trained layers are copied into every second layer of a model
  twice as deep. The new layers in between start with their two output layers (after
  attention and after the feed-forward part) set to zero, weights and bias, so they pass
  their input through unchanged. The grown model starts with exactly the small model's
  answers (checked in full precision: a difference of 0).
- **Experts [3].** A dense feed-forward layer is copied into every expert. Whichever 2 experts
  the router picks, it mixes them with two weights that add up to 1, and both are the same
  copy. So the output is the same as before, and the grown MoE model also starts with the
  dense model's answers.

The optimizer starts fresh after growing, so every fair test in the results gives its control
a fresh optimizer too. The growth scripts were written for an older checkpoint format and are
not part of this repository; the logs in `results/` record each growth step.

## Training settings of the main runs

| Setting | Value |
|---|---|
| Optimizer | AdamW (betas 0.9 and 0.98) with weight decay 1.0 on every weight, LayerNorm included. Only the nine-seed MoE runs (results, section 5) left 1-D weights and routers out of the decay |
| Batch | 512 rows |
| Learning rate | 3.8e-4 unless the results say otherwise (1.9e-4 and 7.6e-5 were also used). It stays constant after the warm-up: there is no decay |
| Warm-up | 500 steps |
| Gradient clipping | 5.0 |
| MoE extra losses | `--aux_alpha 0.1 --z_beta 0.001` |
| Precision | bfloat16 on the GPU |
| Testing | all 9,000 test rows, every 1,000 steps. The first test comes after the first training update |
| Hardware | one NVIDIA L4 GPU (24 GB) per run, in the cloud |

The trainer's built-in defaults are different (for example batch 32), so pass every setting.
`src/train_moe.py` always leaves 1-D weights and routers out of the decay, as the nine-seed
runs did; `src/train_loop.py` decays every weight unless you pass `--no-decay_norms`.

## Running a full-size model

Plain 8-layer model, as in K1 (about 24 ms per step on one L4, so 450,000 steps take about 3
hours):

```bash
python3 src/train_loop.py --fresh --data data/dataset_ladder_v2 \
    --layers 8 --loops 1 --d 256 --dff 1024 --heads 4 --pos rope \
    --batch 512 --lr 3.8e-4 --wd 1.0 --warmup 500 --every 1000 --steps 600000 \
    --ckpt_dir runs/k1 --out runs/k1.json
```

- Looped, as in K2: change `--loops 1` to `--loops 2 --loop_norm end`. K2 applied the final
  LayerNorm once, after both passes; the trainer's default applies it after each pass.
- MoE, as in the nine-seed runs: use `src/train_moe.py` with `--layers 32 --lr 7.6e-5
  --steps 50000`, and add `--experts 16 --topk 2 --moe_every 2 --aux_alpha 0.1 --z_beta 0.001`.
- On a computer without a GPU, add `--dev cpu --no-amp --no-compile --no-fused`. Expect it to
  be far too slow for a full run.

At every test the trainer saves `ckpt_latest.pt`, keeps `ckpt_<step>.pt` when the step is a
multiple of `--ckpt_every`, and rewrites `--out` (a JSON history with one row per test). It can
continue with `--resume`, and refuses when the code, the data or the settings changed since the
checkpoint was made. Every option: [reference](reference.md).

## References

1. T. Chen, I. Goodfellow, J. Shlens. *Net2Net: Accelerating Learning via Knowledge Transfer.*
   2015. [arXiv:1511.05641](https://arxiv.org/abs/1511.05641)
2. C. Wu et al. *LLaMA Pro: Progressive LLaMA with Block Expansion.* 2024.
   [arXiv:2401.02415](https://arxiv.org/abs/2401.02415)
3. A. Komatsuzaki et al. *Sparse Upcycling: Training Mixture-of-Experts from Dense
   Checkpoints.* 2022. [arXiv:2212.05055](https://arxiv.org/abs/2212.05055)
4. W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models
   with Simple and Efficient Sparsity.* 2021. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
5. B. Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* 2022.
   [arXiv:2202.08906](https://arxiv.org/abs/2202.08906)
6. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021.
   [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
7. M. Dehghani et al. *Universal Transformers.* 2018. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
8. B. Liu et al. *Transformers Learn Shortcuts to Automata.* 2022.
   [arXiv:2210.10749](https://arxiv.org/abs/2210.10749)
