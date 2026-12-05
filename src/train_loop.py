#!/usr/bin/env python3
from trainer_core import run

# 🔴 Shared training/evaluation/checkpoint code replaces two drifting copies. Importing
#    this file no longer parses argv, loads a dataset, allocates a GPU, or starts a run.
#
# 🟢 --layers L --loops K still constructs one L-block ModuleList and reuses it K times.
#    K1 and KI have the same initialization-depth scale; K2 has a different one.
#    --loop_norm end makes the repeated stack equivalent to an untied tiled stack whose
#    corresponding weights happen to be equal. It does not make their training identical.
#
# 🟡 The old positional explanation was false: learned embeddings at positions 7,9,11,...
#    receive gradients from input tokens in longer sequences even when EQ never sits there.
#    RoPE removes learned slot parameters but does not guarantee unseen-length success,
#    nor prove that an observed learned-position failure is caused only by position.
#
# 🟡 No code in this review has been executed. Resume equivalence, compiled/eager
#    numerical parity, CUDA capture, memory fit, and L4 throughput require the gates below.
if __name__ == "__main__":
    raise SystemExit(run("loop"))
