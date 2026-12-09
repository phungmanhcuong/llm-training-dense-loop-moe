#!/usr/bin/env python3
"""Train a mixture-of-experts (MoE) model on the S5 chain task. See docs/method.md for a full command.

In every --moe_every-th layer the feed-forward part becomes --experts experts, and a router picks
--topk of them for each token. --aux_alpha weights the loss that keeps the experts evenly used;
--z_beta weights the loss that keeps the router's scores small.

The output layer has 122 classes (the 120 answers plus '=' and padding), so an untrained model
starts near a loss of ln 122 = 4.80, a little above the guessing level of ln 120 = 4.79.

The training run is in trainer_core.py, the model in model.py and moe_block.py; this file only
picks the model family.
"""
from trainer_core import run

if __name__ == "__main__":
    raise SystemExit(run("moe"))
