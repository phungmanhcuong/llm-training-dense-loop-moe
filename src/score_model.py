#!/usr/bin/env python3
"""Score a trained model on the test split of the S5 ladder.

    python3 src/score_model.py MODEL [--data data/dataset_ladder_v2] [--json scores.json]

MODEL is either
  - a released model folder holding config.json and model.safetensors, or
  - a checkpoint (.pt) written by the trainer.

The model is rebuilt with the same code that trains it, run on the CPU in full precision,
and scored on all 1,000 test rows of every chain length. For a mixture-of-experts model it
also reports how evenly each router spreads tokens over its experts.

The test split needs the full dataset folder; build it once with
    python3 src/make_dataset.py data/dataset_ladder_v2
"""
import argparse
import contextlib
import json
from pathlib import Path

import torch

import trainer_core as tc
from cli import normalize_args, parser
from evaluation import LADDER, evaluate
from metrics import contiguous_Lstar
from model import Model

# Settings that change what the model computes. Everything else only affects training.
# loop_norm and damp leave every weight name unchanged, so a model rebuilt without them would
# load cleanly and still compute something else.
SHAPE = ("layers", "loops", "d", "dff", "heads", "pos")
SHAPE_LOOP = ("loop_norm", "damp")
SHAPE_MOE = ("experts", "topk", "moe_every", "moe_offset")


def shape_settings(family):
    return SHAPE + (SHAPE_MOE if family == "moe" else SHAPE_LOOP)


def load(path):
    """Return (config, state_dict) from a release folder or a trainer checkpoint."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file
        config = json.loads((path / "config.json").read_text())
        return config, load_file(path / "model.safetensors")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["args"])
    config["family"] = "moe" if int(config.get("experts", 1)) > 1 else "loop"
    config["step"] = checkpoint.get("step")
    # A model trained under torch.compile saves its weights with an "_orig_mod." prefix.
    state = {name.removeprefix("_orig_mod."): value for name, value in checkpoint["model"].items()}
    return config, state


def build(config, vocab, seq):
    family = config["family"]
    argv = ["--fresh"]
    for name in shape_settings(family):
        if name == "loops" and family == "moe":
            continue
        if name not in config:
            continue
        if isinstance(config[name], bool):  # an on/off switch such as --damp
            argv += [f"--{name}"] if config[name] else []
        else:
            argv += [f"--{name}", str(config[name])]
    args = parser(family).parse_args(argv)
    normalize_args(args, family)
    return Model(args, vocab, seq), args


def score(model_path, data_dir):
    config, state = load(model_path)
    meta, data, _, manifest = tc.load_data(Path(data_dir))
    model, args = build(config, meta["vocab"], meta["max_L"] + 2)
    model.load_state_dict(state, strict=True)
    experts, topk = args.experts, args.topk  # the settings the model was rebuilt with
    with torch.no_grad():
        accuracy, _, router = evaluate(model, data["test"], manifest, contextlib.nullcontext,
                                       "cpu", experts=experts, topk=topk)
    blocks = [
        {"effective_experts": round(row["effective_experts"], 2), "idle_experts": row["dead"],
         "largest_share": round(row["max_share"], 3)}
        for row in router["per_application"]
    ]
    if config["family"] == "moe":
        kind = "MoE"
    elif int(config.get("loops", 1)) > 1:
        kind = "looped"
    else:
        kind = "dense"
    return {
        "model": Path(model_path).name,
        "family": config["family"],
        "kind": kind,
        "step": config.get("step"),
        # Weights only: the fixed RoPE tables are saved with the model but are not parameters.
        "parameters": sum(value.numel() for value in model.parameters()),
        "accuracy": {str(level): round(value, 4) for level, value in accuracy.items()},
        "L_star": contiguous_Lstar(accuracy, levels=LADDER),
        "experts": experts,
        "router": blocks,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("model", help="release folder (config.json + model.safetensors) or checkpoint .pt")
    cli.add_argument("--data", default="data/dataset_ladder_v2")
    cli.add_argument("--json", help="also write the scores to this file")
    options = cli.parse_args()

    result = score(options.model, options.data)
    print(f"{result['model']}: {result['kind']}, step {result['step']}, "
          f"{result['parameters']:,} parameters")
    print("  chain length  " + "  ".join(f"{level:>5}" for level in result["accuracy"]))
    print("  accuracy      " + "  ".join(f"{value:5.3f}" for value in result["accuracy"].values()))
    print(f"  L* (longest prefix of lengths at >= 95%): {result['L_star']}")
    if result["router"]:
        worst = min(block["effective_experts"] for block in result["router"])
        idle = sum(block["idle_experts"] for block in result["router"])
        print(f"  router: {len(result['router'])} expert blocks, fewest effective experts "
              f"{worst} of {result['experts']}, idle experts in total {idle}")
    if options.json:
        Path(options.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
