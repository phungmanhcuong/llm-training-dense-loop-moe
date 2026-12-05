#!/usr/bin/env python3
"""Build docs/results.md, the charts and the README results block from the files in results/.

    python3 scripts/make_report.py           write everything
    python3 scripts/make_report.py --check   fail if docs/results.md or the README block is stale

Every number in the docs comes from here, so the docs cannot drift away from the data.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
README = ROOT / "README.md"
RUNGS = ["2", "3", "4", "5", "6", "8", "10", "12", "16"]

# One colour per model family in every chart, checked for colour-blind safety in light and dark mode.
COLORS = {
    "light": {"dense": "#257de0", "loop": "#f47230", "moe": "#00b894",
              "surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6"},
    "dark": {"dense": "#338ced", "loop": "#e76624", "moe": "#00a888",
             "surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#383838"},
}

SPEED_ARMS = [  # name, layers, loops, family
    ("K1", 8, 1, "dense"), ("K2", 8, 2, "loop"), ("D16", 16, 1, "dense"),
    ("K4", 8, 4, "loop"), ("D32", 32, 1, "dense"), ("K8", 8, 8, "loop"),
]

EVAL = re.compile(r"^ +(\d+) loss ([\d.]+).*?\| ((?:L\d+ [\d.]+ ?)+)\| L\*=(\d+)")


# ---------------------------------------------------------------- loading


def load_history(name):
    """An eval history from results/histories: {step: row}."""
    rows = {}
    for line in (RESULTS / "histories" / name).read_text().splitlines():
        row = json.loads(line)
        rows[row["step"]] = row
    return rows


def load_log(path):
    """The evaluation lines of a training log: {step: row}."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        match = EVAL.match(line)
        if match:
            pairs = re.findall(r"L(\d+) ([\d.]+)", match.group(3))
            rows[int(match.group(1))] = {"step": int(match.group(1)), "loss": float(match.group(2)),
                                         "acc": {k: float(v) for k, v in pairs},
                                         "L_star": int(match.group(4))}
    return rows


def load_speed():
    runs = {}
    for line in (RESULTS / "speed_l4.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "RESULT":
            runs.setdefault(parts[1], []).append(float(parts[3]))
    return runs


def load_seeds():
    seeds = []
    for path in sorted((RESULTS / "moe_16expert_seeds").glob("seed_*.log")):
        rows = load_log(path)
        last = rows[max(rows)] if rows else None
        warnings = sorted(set(re.findall(r"🔴 ([A-Z-]+)", path.read_text())))
        seeds.append({"seed": path.stem.removeprefix("seed_"), "last_step": last["step"] if last else None,
                      "L_star": last["L_star"] if last else None, "loss": last["loss"] if last else None,
                      "warnings": warnings})
    ran = [s for s in seeds if s["last_step"] and s["last_step"] >= 40000]
    ran.sort(key=lambda s: (-s["L_star"], s["seed"]))
    stopped = [s for s in seeds if s not in ran]
    return ran, stopped


def non_embedding_parameters(layers, loops):
    """Count with the real model code, so the table cannot disagree with the trainer."""
    sys.path.insert(0, str(ROOT / "src"))
    import trainer_core as tc

    args = tc.parser("loop").parse_args(["--fresh", "--layers", str(layers), "--loops", str(loops), "--d", "256",
                                         "--dff", "1024", "--heads", "4", "--pos", "rope"])
    tc.normalize_args(args, "loop")
    model = tc.Model(args, 122, 18)
    return sum(p.numel() for p in model.parameters()) - model.emb.weight.numel()


# ---------------------------------------------------------------- formatting


def pct(value):
    return f"{100 * value:.1f}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def anchor(heading):
    text = re.sub(r"[^a-z0-9 -]", "", heading.lower())
    return "#" + text.replace(" ", "-")


def picture(name, alt):
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="assets/{name}-dark.svg">\n'
            f'  <img alt="{alt}" src="assets/{name}-light.svg" width="760">\n</picture>')


def matched(bigger, control, steps, labels):
    """Rows that compare two runs at the same steps."""
    rows = []
    for step in steps:
        a, b = bigger[step], control[step]
        rows.append([f"{step:,}", f"{a['L_star']} vs {b['L_star']}"] +
                    [f"{pct(a['acc'][k])} vs {pct(b['acc'][k])}" for k in ("8", "12", "16")])
    return table(["Step", f"L* ({labels})", "Length 8", "Length 12", "Length 16"], rows)


# ---------------------------------------------------------------- charts


def setup_axes(plt, mode):
    c = COLORS[mode]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["grid"])
    ax.tick_params(colors=c["muted"], labelsize=10)
    ax.grid(axis="y", color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax, c


def heading(ax, c, title, note):
    ax.set_title(title, color=c["text"], fontsize=12.5, loc="left", pad=22)
    ax.text(0, 1.02, note, transform=ax.transAxes, color=c["muted"], fontsize=9.5)


def save(fig, c, path):
    fig.tight_layout()
    fig.savefig(path, format="svg", facecolor=c["surface"], metadata={"Date": None})


def accuracy_chart(plt, mode, series, title, note, path):
    """series: list of (label, family, accuracy by chain length)."""
    fig, ax, c = setup_axes(plt, mode)
    xs = list(range(len(RUNGS)))
    ax.axhline(95, color=c["muted"], linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(RUNGS) - 1 + 2.8, 96.5, "95% = solved", color=c["muted"], fontsize=9, ha="right")
    ends = []
    for label, family, acc in series:
        ys = [100 * acc[r] for r in RUNGS]
        ax.plot(xs, ys, color=c[family], linewidth=2, marker="o", markersize=7,
                markeredgecolor=c["surface"], markeredgewidth=2, label=label)
        ends.append([ys[-1], label])
    ends.sort()
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 6:  # keep the two end labels apart
        middle = (ends[0][0] + ends[1][0]) / 2
        ends[0][0], ends[1][0] = middle - 3, middle + 3
    for y, label in ends:
        ax.annotate(label, (xs[-1], y), xytext=(9, 0), textcoords="offset points", color=c["text"],
                    fontsize=10, va="center")
    ax.set_xticks(xs, RUNGS)
    ax.set_xlim(-0.3, len(RUNGS) - 1 + 2.9)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Chain length (how many permutations to multiply)", color=c["muted"], fontsize=10)
    ax.set_ylabel("Test accuracy (%)", color=c["muted"], fontsize=10)
    heading(ax, c, title, note)
    legend = ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    for text in legend.get_texts():
        text.set_color(c["text"])
    save(fig, c, path)
    plt.close(fig)


def seeds_chart(plt, mode, ran, stopped, path):
    fig, ax, c = setup_axes(plt, mode)
    labels = [s["seed"] for s in ran + stopped]
    xs = list(range(len(labels)))
    values = [s["L_star"] for s in ran]
    bars = ax.bar(xs[:len(ran)], values, width=0.62, color=c["moe"], edgecolor=c["surface"], linewidth=2)
    for bar, value in zip(bars, values):
        text = str(value) if value else "never\nlearned"
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.3, text, ha="center", color=c["text"],
                fontsize=10 if value else 8.5)
    for x, seed in zip(xs[len(ran):], stopped):
        ax.text(x, 0.3, f"log stops\nat step {seed['last_step']:,}", ha="center", color=c["muted"], fontsize=8.5)
    ax.set_xticks(xs, labels, fontsize=9)
    ax.set_ylim(0, 14)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("Random seed (everything else identical)", color=c["muted"], fontsize=10)
    ax.set_ylabel("Longest chain solved (L*)", color=c["muted"], fontsize=10)
    heading(ax, c, "One MoE recipe, 9 random seeds: from never learning to chains of 12",
            "32 layers, 16 experts, top-2 routing; up to 50,000 steps on one NVIDIA L4 each")
    save(fig, c, path)
    plt.close(fig)


def draw_charts(data):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "path"
    matplotlib.rcParams["svg.hashsalt"] = "llm-training-dense-loop-moe"
    import matplotlib.pyplot as plt

    ASSETS.mkdir(parents=True, exist_ok=True)
    k1, k2 = data["k1"], data["k2"]
    dense, moe, step = data["dense_low"], data["moe_low"], data["moe_step"]
    for mode in ("light", "dark"):
        accuracy_chart(plt, mode,
                       [("plain: 8 layers once", "dense", k1["recorded"]),
                        ("looped: 8 layers twice", "loop", k2["recorded"])],
                       "Same 6.3M parameters: running the 8 layers twice solves longer chains",
                       "Best test accuracy seen during training", ASSETS / f"k1-vs-k2-{mode}.svg")
        accuracy_chart(plt, mode,
                       [("dense", "dense", dense[step]["acc"]),
                        ("MoE, 8 experts", "moe", moe[step]["acc"])],
                       "Trained the same way, dense and mixture-of-experts end up level",
                       f"16 layers, same starting weights, same learning rate, step {step:,}",
                       ASSETS / f"dense-vs-moe-{mode}.svg")
        seeds_chart(plt, mode, data["ran"], data["stopped"], ASSETS / f"moe-seeds-{mode}.svg")


# ---------------------------------------------------------------- documents

H1 = "1. Running the same layers twice"
H2 = "2. More layers"
H3 = "3. A lower learning rate"
H4 = "4. Dense vs mixture-of-experts"
H5 = "5. One MoE recipe, nine seeds"
H6 = "6. Training speed on one GPU"
H7 = "7. Saved models, scored again"


def build(params=None):
    k1k2 = json.loads((RESULTS / "k1_vs_k2.json").read_text())
    k1, k2 = k1k2["K1_plain_8_layers"], k1k2["K2_looped_8x2"]
    grown16 = load_history("dense-16layer-run10c.jsonl")
    reset8 = load_history("dense-8layer-reset-control.jsonl")
    reset16 = load_history("dense-16layer-reset-control.jsonl")
    grown32 = load_log(RESULTS / "logs/dense-32layer-full-lr.log")
    low16 = load_log(RESULTS / "logs/dense-16layer-low-lr.log")
    moe16 = load_log(RESULTS / "logs/moe-16layer-8expert-low-lr.log")
    rescored = json.loads((RESULTS / "rescored_models.json").read_text())
    speed = load_speed()
    ran, stopped = load_seeds()
    if params is None:
        params = {(layers, loops): non_embedding_parameters(layers, loops) for _, layers, loops, _ in SPEED_ARMS}

    moe_step = max(set(low16) & set(moe16))  # the last step both runs reached
    best_dense = max(r["L_star"] for r in low16.values() if r["step"] <= moe_step)
    best_moe = max(r["L_star"] for r in moe16.values())
    learned = [s for s in ran if s["L_star"] > 0]
    top_seed = max(s["L_star"] for s in ran)

    speed_rows = []
    for name, layers, loops, family in SPEED_ARMS:
        times = speed[name]
        speed_rows.append([f"{name}: {'looped' if family == 'loop' else 'plain'}", f"{layers} × {loops}",
                           layers * loops, f"{params[(layers, loops)]:,}",
                           " and ".join(f"{t:.1f}" for t in times), f"{statistics.mean(times):.1f}"])

    how = {"dense-8layer-run8": "from scratch, learned positions", "dense-8layer-run9": "from scratch",
           "dense-8layer-K1-run10b": "from scratch (K1)", "dense-16layer-run10c": "grown from 8 layers",
           "dense-32layer-half-lr-early": "grown from 16 layers", "dense-32layer-half-lr": "grown from 16 layers",
           "dense-32layer-full-lr": "grown from 16 layers", "moe-16layer-8expert": "grown from dense 16 layers",
           "moe-32layer-8expert": "grown from dense 32 layers"}
    rescored_rows = []
    for r in rescored:
        family = f"MoE, {r['experts']} experts" if r["family"] == "moe" else "dense"
        name = f"**{r['model']}**" if r["released"] else r["model"]
        rescored_rows.append([name, family, r["layers"], how[r["model"]], f"{r['learning_rate']:g}",
                              f"{r['step']:,}", r["L_star"], pct(r["accuracy"]["8"]), pct(r["accuracy"]["16"])])

    seed_rows = []
    for s in ran + stopped:
        if s["L_star"] is None:
            result = "no result"
        elif s["last_step"] < 40000:
            result = f"{s['L_star']} (log stops early)"
        else:
            result = "never learned" if s["L_star"] == 0 else s["L_star"]
        seed_rows.append([s["seed"], f"{s['last_step']:,}", result, f"{s['loss']:.3f}",
                          ", ".join(s["warnings"]) or "-"])

    d50, c50 = grown16[50000], reset8[50000]
    d24, c24 = grown32[24000], reset16[24000]
    lr3, full3 = low16[3000], reset16[3000]
    dense_end, moe_end = low16[moe_step], moe16[moe_step]

    results_md = f"""# Results

Every number on this page is rebuilt from the files in [`results/`](../results/) by
`python3 scripts/make_report.py`, and a test fails if the page and the data disagree.
[`results/SOURCES.md`](../results/SOURCES.md) names the original file behind each one.

**How to read the numbers.** Each model reads a chain of 2 to 16 permutations of 5 items and
must name their product: one of 120 answers, so guessing scores 0.8%. **L\\*** is the longest
chain length that the model solves, together with every shorter tested length, at 95% or better.
The tested lengths are 2, 3, 4, 5, 6, 8, 10, 12 and 16.

**Fair tests.** Most comparisons below start two runs from the same weights and change one
thing only. Both runs are then compared at the same step. Each fair test is one run per side,
so small differences can be noise.

## {H1}

A *looped* model runs the same 8 layers twice, so it computes 16 layers deep with the
parameters of 8. Both models below have **{k1['non_embedding_parameters']:,}** parameters
(not counting the input embedding).

{picture("k1-vs-k2", "Line chart: test accuracy by chain length for the plain and the looped 8-layer model")}

{table(["Chain length", "Plain: 8 layers (K1)", "Looped: 8 layers × 2 (K2)"],
       [[r, pct(k1["recorded"][r]), pct(k2["recorded"][r])] for r in RUNGS])}

| | Plain (K1) | Looped (K2) |
|---|---|---|
| **L\\*** | **{k1['L_star']}** | **{k2['L_star']}** |
| Training steps | {k1['steps']:,} | {k2['steps']:,} |

- The looped model is better at every length from 3 up, after about a quarter of the steps.
- These are the **best** scores seen during each run (one test every 1,000 steps), so they
  read a little high. K1's were recomputed here from its full history and match the run
  report exactly. K2's full history and model were kept in a cloud storage bucket that no
  longer exists, so its numbers come from the run report alone.
- Not perfectly matched: K1 used `torch.compile` and K2 did not, and the looped model's
  output layers start at a smaller scale.

## {H2}

The deeper models were *grown*: the trained smaller model was copied into the first layers
and the new layers started as copies that change nothing, so the grown model began with
exactly the smaller model's answers. Each control kept the smaller model and only restarted
its optimizer, which the growing step also does.

**8 → 16 layers** (cells show 16 layers vs 8 layers):

{matched(grown16, reset8, [0, 10000, 50000], "16 vs 8")}

**16 → 32 layers** (cells show 32 layers vs 16 layers):

{matched(grown32, reset16, [0, 11000, 24000], "32 vs 16")}

- Going from 8 to 16 layers helped clearly: by step 50,000, L\\* {d50['L_star']} vs {c50['L_star']}, and
  at length 8 {pct(d50['acc']['8'])} vs {pct(c50['acc']['8'])}.
- Going from 16 to 32 layers did nothing for the first 11,000 steps, then pulled ahead: at
  step 24,000, length 16 is {pct(d24['acc']['16'])} vs {pct(c24['acc']['16'])}.

## {H3}

Same 16-layer starting weights, fresh optimizer, two learning rates (cells show 20% of the
rate vs the full rate of 3.8e-4):

{matched(low16, reset16, [3000, 24000], "20% vs full")}

At a fifth of the learning rate, the model reached L\\* = {lr3['L_star']} within 3,000 steps; at the full
rate it stayed at {full3['L_star']}. This was the biggest single gain in the project. A run that has
stopped improving should get a lower learning rate before anyone concludes that the model is
too small.

## {H4}

The MoE model was grown from the 16-layer dense model: the feed-forward layer of every second
block became 8 identical copies (*experts*), and a small router picks 2 of them for each
token. It started with exactly the dense model's answers. The dense control kept the dense
model. Both then trained at the same lower learning rate.

{picture("dense-vs-moe", "Line chart: test accuracy by chain length for the dense and the MoE 16-layer models")}

{table(["Chain length", f"Dense (step {moe_step:,})", f"MoE, 8 experts (step {moe_step:,})"],
       [[r, pct(dense_end["acc"][r]), pct(moe_end["acc"][r])] for r in RUNGS])}

| | Dense | MoE, 8 experts |
|---|---|---|
| **L\\*** at step {moe_step:,} | **{dense_end['L_star']}** | **{moe_end['L_star']}** |
| Best L\\* during the run | {best_dense} | {best_moe} |

The experts added nothing that the dense model did not reach on its own. The 32-layer MoE in
section 7 scores higher than the 32-layer dense model, but those two trained at different
learning rates, so that gap is no evidence for experts.

## {H5}

A bigger MoE (32 layers, 16 experts, 151 million parameters) was trained 9 times with the same
settings and different random seeds.

{picture("moe-seeds", "Bar chart: longest chain solved by each of the 9 seeds")}

{table(["Seed", "Last step", "L* at the end", "Loss at the end", "Warnings printed"], seed_rows)}

- {len(learned)} of the {len(ran)} runs that went the distance learned the task; the best reached L\\* = {top_seed}.
- {len(ran) - len(learned)} runs never learned: their loss stayed near the level of guessing.
- The trainer printed router warnings in almost every run. A later review of the trainer found
  that this version of the check also fires on normal behaviour (with 2 of 16 experts per
  token, some experts are always idle), so the warnings are listed but not used as evidence.

One run of a recipe is not enough to judge it.

## {H6}

Milliseconds per training step on one NVIDIA L4 (batch 512), measured twice in opposite orders.

{table(["Setup", "Layers × loops", "Depth", "Parameters (no embedding)", "ms per step", "Mean"], speed_rows)}

A looped model takes about as long as a plain model of the same depth (a few percent less).
Looping saves parameters, not time.

## {H7}

Every saved model that survives, scored again on the CPU with `src/score_model.py` (all 9,000
test rows). Where a training history exists at the same step, the new scores agree with it to
within 0.6 percentage points. The two models in **bold** are published in the GitHub release.

{table(["Model", "Family", "Layers", "How it was made", "Learning rate", "Step", "L*", "Length 8", "Length 16"],
       rescored_rows)}

Download the release models from the [latest release](../../../releases/latest).
"""

    readme_block = f"""| Question | Answer | Details |
|---|---|---|
| Does running the same 8 layers twice help? | **Yes.** Same {k1['non_embedding_parameters'] / 1e6:.1f}M parameters: L\\* {k1['L_star']} plain, {k2['L_star']} looped | [results 1](docs/results.md{anchor(H1)}) |
| Do more layers help? | **Yes, up to a point.** Grown from 8 to 16 layers: L\\* {d50['L_star']} vs {c50['L_star']} after 50,000 steps. From 16 to 32: no gain for 11,000 steps, then ahead | [results 2](docs/results.md{anchor(H2)}) |
| Does a lower learning rate help? | **Most of all.** 16 layers at 20% of the rate: L\\* {lr3['L_star']} in 3,000 steps, against {full3['L_star']} at the full rate | [results 3](docs/results.md{anchor(H3)}) |
| Do experts (MoE) help? | **Not here.** Trained the same way, dense and MoE both peak at L\\* {best_dense} and end level | [results 4](docs/results.md{anchor(H4)}) |
| Is one training run enough? | **No.** One MoE recipe, 9 seeds: L\\* from 0 to {top_seed}; {len(ran) - len(learned)} runs never learned | [results 5](docs/results.md{anchor(H5)}) |
| Does looping save time? | **No.** It saves parameters, not compute | [results 6](docs/results.md{anchor(H6)}) |"""

    data = {"k1": k1, "k2": k2, "dense_low": low16, "moe_low": moe16, "moe_step": moe_step,
            "ran": ran, "stopped": stopped}
    return results_md, readme_block, data


def replace_block(text, block):
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{block}\n{end}{tail}"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    results_md, readme_block, data = build()
    readme = README.read_text()
    new_readme = replace_block(readme, readme_block)
    target = DOCS / "results.md"
    if options.check:
        stale = []
        if not target.exists() or target.read_text() != results_md:
            stale.append("docs/results.md")
        if new_readme != readme:
            stale.append("README.md")
        if stale:
            sys.exit("out of date, run scripts/make_report.py: " + ", ".join(stale))
        print("docs match the data")
        return
    DOCS.mkdir(exist_ok=True)
    target.write_text(results_md)
    README.write_text(new_readme)
    draw_charts(data)
    print("wrote docs/results.md, the README results block and docs/assets/*.svg")


if __name__ == "__main__":
    main()
