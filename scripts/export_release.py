#!/usr/bin/env python3
"""Turn a trainer checkpoint into a release folder: weights, settings and test scores.

    python3 scripts/export_release.py CHECKPOINT OUT_DIR --made-from "how this model was made"

The folder holds
  model.safetensors  the weights only (a safetensors file cannot carry code, unlike a .pt pickle)
  config.json        the settings that rebuild the model, plus the main training facts
  scores.json        accuracy on the test split, measured on the exported files themselves
"""
import argparse
import json
import sys
from pathlib import Path

from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_model  # noqa: E402

TRAINING = ("lr", "wd", "batch", "warmup", "clip", "seed", "aux_alpha", "z_beta")


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("checkpoint")
    cli.add_argument("out")
    cli.add_argument("--made-from", required=True, help="one plain sentence on how the model was made")
    cli.add_argument("--data", default="data/dataset_ladder_v2")
    options = cli.parse_args()

    config, state = score_model.load(options.checkpoint)
    meta = json.loads((Path(options.data) / "meta.json").read_text())
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=False)

    save_file({name: value.contiguous() for name, value in state.items()}, str(out / "model.safetensors"))

    release = {"family": config["family"], "vocab": meta["vocab"], "seq": meta["max_L"] + 2}
    for name in score_model.shape_settings(config["family"]):
        if name == "loops" and config["family"] == "moe":
            continue
        if name in config:  # checkpoints from before a setting existed used its default
            release[name] = config[name]
    release["step"] = config.get("step")
    release["training"] = {name: config[name] for name in TRAINING if name in config}
    release["dataset"] = "dataset_ladder_v2, built by src/make_dataset.py (random seed 20260905)"
    release["made_from"] = options.made_from
    (out / "config.json").write_text(json.dumps(release, indent=2) + "\n")

    # Score the exported files, not the checkpoint, so a broken export cannot hide.
    result = score_model.score(out, options.data)
    (out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{out}: L* {result['L_star']}, accuracy at length 16 {result['accuracy']['16']}")


if __name__ == "__main__":
    main()
