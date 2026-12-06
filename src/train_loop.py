#!/usr/bin/env python3
"""Train a dense or looped model on the S5 chain task. See README.md for a full command.

--layers N --loops K builds N different layers and runs the whole stack K times, so the model
computes N x K layers deep with the parameters of N. --loops 1 is an ordinary dense model.
--loop_norm end applies the final LayerNorm once after all K passes instead of after each pass.

All the code is in trainer_core.py; this file only picks the model family.
"""
from trainer_core import run

if __name__ == "__main__":
    raise SystemExit(run("loop"))
