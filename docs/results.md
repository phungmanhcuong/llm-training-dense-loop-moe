# Results

Every number on this page is rebuilt from the files in [`results/`](../results/) by
`python3 scripts/make_report.py`, and a test fails if the page and the data disagree.
[`results/SOURCES.md`](../results/SOURCES.md) names the original file behind each one.

**How to read the numbers.** Each model reads a chain of 2 to 16 permutations of 5 items and
must name their product: one of 120 answers, so guessing scores 0.8%. **L\*** is the longest
chain length that the model solves, together with every shorter tested length, at 95% or better.
The tested lengths are 2, 3, 4, 5, 6, 8, 10, 12 and 16.

**Fair tests.** Most comparisons below start two runs from the same weights and change one
thing only. Both runs are then compared at the same step. Each fair test is one run per side,
so small differences can be noise.

## 1. Running the same layers twice

A *looped* model runs the same 8 layers twice, so it computes 16 layers deep with the
parameters of 8. Both models below have **6,341,632** parameters
(not counting the input embedding).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/k1-vs-k2-dark.svg">
  <img alt="Line chart: test accuracy by chain length for the plain and the looped 8-layer model" src="assets/k1-vs-k2-light.svg" width="760">
</picture>

| Chain length | Plain: 8 layers (K1) | Looped: 8 layers × 2 (K2) |
|---|---|---|
| 2 | 99.8% | 99.4% |
| 3 | 97.0% | 99.3% |
| 4 | 93.1% | 98.8% |
| 5 | 88.5% | 98.6% |
| 6 | 80.4% | 97.0% |
| 8 | 53.2% | 92.5% |
| 10 | 26.3% | 81.8% |
| 12 | 9.8% | 63.0% |
| 16 | 2.2% | 24.8% |

| | Plain (K1) | Looped (K2) |
|---|---|---|
| **L\*** | **3** | **6** |
| Training steps | 449,000 | 120,000 |

- The looped model is better at every length from 3 up, after about a quarter of the steps.
- These are the **best** scores seen at each length during each run (one test every 1,000
  steps). The best at one length can come from a different step than the best at another, so
  they read a little high. K1's were recomputed here from its full history and match the run
  report exactly. K2's full history and model were kept in a cloud storage bucket that no
  longer exists, so its numbers come from the run report alone.
- Not perfectly matched: K1 used `torch.compile` and K2 did not, and the looped model's
  output layers start at a smaller scale. Each side is one run.
- Both used a learning rate of 3.8e-4. A plain 8-layer model trained differently did better
  than K1: `dense-8layer-run8` (9e-05 learning rate, learned positions) reached
  L\* 5 (section 7). So 3 is not the limit for 8 plain layers.

## 2. More layers

The deeper models were *grown*: the trained layers were copied into every second layer of a
model twice as deep, and the new layers in between started with their output weights at zero,
so they changed nothing. The grown model began with exactly the smaller model's answers
(checked in full precision: a difference of 0). Each control kept the smaller model and only
restarted its optimizer, which the growing step also does. The first test ("step 0") was taken
after the first training update, so the two sides already differ there by a few tenths of a
percentage point.

**8 → 16 layers** (cells show 16 layers vs 8 layers):

| Step | L* (16 vs 8) | Length 8 | Length 12 | Length 16 |
|---|---|---|---|---|
| 0 | 3 vs 3 | 50.0% vs 50.2% | 8.3% vs 8.1% | 1.1% vs 1.1% |
| 10,000 | 3 vs 3 | 71.5% vs 49.0% | 33.5% vs 6.9% | 7.6% vs 1.2% |
| 50,000 | 5 vs 2 | 86.1% vs 46.7% | 61.3% vs 7.7% | 20.2% vs 1.0% |

**16 → 32 layers** (cells show 32 layers vs 16 layers):

| Step | L* (32 vs 16) | Length 8 | Length 12 | Length 16 |
|---|---|---|---|---|
| 0 | 5 vs 5 | 85.8% vs 85.7% | 60.3% vs 60.3% | 21.9% vs 22.2% |
| 11,000 | 5 vs 5 | 85.7% vs 85.9% | 66.3% vs 65.7% | 27.7% vs 24.9% |
| 24,000 | 6 vs 5 | 89.0% vs 84.5% | 70.1% vs 63.1% | 37.6% vs 24.4% |

- Going from 8 to 16 layers helped clearly: by step 50,000, L\* 5 vs 2, and
  at length 8 86.1% vs 46.7%.
- Going from 16 to 32 layers helped less, and only after a while. Before step 9,000 the
  two traded places from test to test (32 layers ahead at length 16 in 5 of 9
  tests); from step 9,000 on, 32 layers were ahead at length 16 in every test, and at
  step 24,000 length 16 is 37.6% vs 24.4%.
- The control stopped at step 24,000. The 32-layer run went on alone at the same rate and
  slipped back later: at step 80,000 it was at L\* 5, with length 16 at 30.2%.

## 3. A lower learning rate

Same 16-layer starting weights, fresh optimizer, two learning rates (cells show 20% of the
rate vs the full rate of 3.8e-4):

| Step | L* (20% vs full) | Length 8 | Length 12 | Length 16 |
|---|---|---|---|---|
| 3,000 | 8 vs 5 | 95.1% vs 86.0% | 85.9% vs 65.7% | 53.5% vs 26.8% |
| 24,000 | 6 vs 5 | 94.5% vs 84.5% | 80.8% vs 63.1% | 45.6% vs 24.4% |

At a fifth of the learning rate, the model reached L\* = 8 within 3,000 steps; at the full
rate it stayed at 5. It did not hold that peak: at step 50,000 it was at L\* 6,
and length 16 had dropped from 53.5% to 42.0%. At step 24,000, the last test
both runs reached, it was still ahead: L\* 6 vs 5.

This gain was as large as the ones from looping or from more layers, and it cost nothing: the
model stayed the same. All runs here kept the learning rate constant after the warm-up, with
no decay. Lowering it partway does by hand what the decay in most training recipes does. A run
that has stopped improving should get a lower learning rate before anyone concludes that the
model is too small.

## 4. Dense vs mixture-of-experts

The MoE model was grown from the 16-layer dense model: the feed-forward layer of every second
block became 8 identical copies (*experts*), and a small router picks 2 of them for each
token. It started with exactly the dense model's answers. The dense control kept the dense
model. Both then trained at the same lower learning rate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dense-vs-moe-dark.svg">
  <img alt="Line chart: test accuracy by chain length for the dense and the MoE 16-layer models" src="assets/dense-vs-moe-light.svg" width="760">
</picture>

| Chain length | Dense (step 42,000) | MoE, 8 experts (step 42,000) |
|---|---|---|
| 2 | 99.5% | 99.5% |
| 3 | 99.5% | 99.6% |
| 4 | 98.6% | 98.9% |
| 5 | 98.8% | 98.8% |
| 6 | 97.9% | 97.1% |
| 8 | 93.4% | 93.6% |
| 10 | 88.9% | 87.8% |
| 12 | 81.6% | 81.9% |
| 16 | 47.5% | 48.1% |

| | Dense | MoE, 8 experts |
|---|---|---|
| **L\*** at step 42,000 | **6** | **6** |
| Best L\* during the run | 8 | 8 |

The experts added nothing that the dense model did not reach on its own. The 32-layer MoE in
section 7 scores higher than the 32-layer dense model, but those two trained at different
learning rates, so that gap is no evidence for experts.

## 5. One MoE recipe, nine seeds

A bigger MoE (32 layers, 16 experts, 151 million parameters) was trained 9 times with the same
settings and different random seeds. Each run that went the distance was stopped once and
continued from its last save, between steps 1,000 and 12,000. Its log starts
there, so the first steps are not shown.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/moe-seeds-dark.svg">
  <img alt="Bar chart: longest chain solved by each of the 9 seeds" src="assets/moe-seeds-light.svg" width="760">
</picture>

| Seed | Last step | L* at the end | Loss at the end | Warnings printed |
|---|---|---|---|---|
| 2024 | 50,001 | 12 | 0.136 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 12345 | 50,001 | 8 | 0.119 | DEAD-EXPERTS |
| 20260905 | 50,001 | 8 | 0.177 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 4243 | 50,001 | 8 | 0.168 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 65537 | 50,001 | 8 | 0.114 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 8191 | 50,001 | 8 | 0.144 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 1337 | 48,000 | never learned | 4.058 | ROUTER-NOT-ROUTING |
| 31337 | 50,001 | never learned | 3.636 | DEAD-EXPERTS, ROUTER-NOT-ROUTING |
| 31337000 | 3,000 | 0 (log stops early) | 4.886 | - |

- 6 of the 8 runs that went the distance learned the task; the best reached L\* = 12.
- 2 runs never learned the task. Their loss did fall below the guessing level
  (4.1 and 3.6, against 4.79), but at the end they still got only
  1.3% to 3.1% of the chains of length 3 or more right (guessing gets 0.8%).
- The trainer printed router warnings in almost every run. They also fire on healthy runs: the
  best seed, 2024, printed DEAD-EXPERTS and ROUTER-NOT-ROUTING and still reached
  L\* = 12. So the warnings are listed but not used as evidence.

One run of a recipe is not enough to judge it.

## 6. Training speed on one GPU

Milliseconds per training step on one NVIDIA L4 (batch 512). Each setup was timed twice: once
in a first round, then again in a second round run in the opposite order.

| Setup | Layers × loops | Depth | Parameters (no embedding) | ms per step | Mean |
|---|---|---|---|---|---|
| K1: plain | 8 × 1 | 8 | 6,341,632 | 24.0 (second run missing) | 24.0 |
| K2: looped | 8 × 2 | 16 | 6,341,632 | 46.2 and 46.8 | 46.5 |
| D16: plain | 16 × 1 | 16 | 12,651,520 | 47.9 and 48.6 | 48.2 |
| K4: looped | 8 × 4 | 32 | 6,341,632 | 90.8 and 92.1 | 91.4 |
| D32: plain | 32 × 1 | 32 | 25,271,296 | 95.8 and 96.5 | 96.2 |
| K8: looped | 8 × 8 | 64 | 6,341,632 | 180.9 and 181.1 | 181.0 |

K1's second run is missing from the log. An extra K1 run before the first round gave 23.9 ms.

A looped model takes about as long as a plain model of the same depth (a few percent less).
Looping saves parameters, not time.

## 7. Saved models, scored again

Every saved model that survives, scored again on the CPU with `src/score_model.py` (all 9,000
test rows). Where a training history exists at the same step, the new scores agree with it to
within 0.6 percentage points. The two models in **bold** are published in the GitHub release.

| Model | Family | Layers | How it was made | Learning rate | Step | L* | Length 8 | Length 16 |
|---|---|---|---|---|---|---|---|---|
| dense-8layer-run8 | dense | 8 | from scratch, learned positions | 9e-05 | 417,000 | 5 | 0.6% | 1.1% |
| dense-8layer-K1-run10b | dense | 8 | from scratch (K1) | 0.00038 | 450,000 | 3 | 49.6% | 1.1% |
| dense-8layer-run9 | dense | 8 | from scratch | 1.8e-05 | 600,000 | 4 | 0.8% | 1.3% |
| dense-16layer-run10c | dense | 16 | grown from 8 layers | 0.00038 | 184,000 | 5 | 86.1% | 20.9% |
| dense-32layer-half-lr-early | dense | 32 | grown from 16 layers | 0.00019 | 12,000 | 6 | 91.1% | 44.2% |
| dense-32layer-full-lr | dense | 32 | grown from 16 layers | 0.00038 | 48,000 | 5 | 90.2% | 41.4% |
| **dense-32layer-half-lr** | dense | 32 | grown from 16 layers | 0.00019 | 53,000 | 6 | 91.9% | 51.6% |
| moe-16layer-8expert | MoE, 8 experts | 16 | grown from dense 16 layers | 7.6e-05 | 5,000 | 8 | 95.5% | 53.2% |
| **moe-32layer-8expert** | MoE, 8 experts | 32 | grown from dense 32 layers | 7.6e-05 | 12,000 | 8 | 95.9% | 63.4% |

Download the release models from the [latest release](../../../releases/latest).
