"""The task and the three model families in 30 seconds: no GPU, no download, no training.

    python3 examples/quickstart/quickstart.py

It reads the first chain of the shipped test split, works out the answer the slow way, and
builds one small model of each family to count its weights.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cli import normalize_args, parser  # noqa: E402
from make_dataset import ALL, IDX, product  # noqa: E402
from model import Model  # noqa: E402

FAMILIES = (
    ("dense: 2 layers", "loop", ["--loops", "1"]),
    ("looped: 2 layers run twice", "loop", ["--loops", "2"]),
    ("MoE: 2 layers, 4 experts", "moe", ["--experts", "4"]),
)


def first_test_row():
    with open(ROOT / "data" / "dataset_ladder_v2" / "test.jsonl") as stream:
        return json.loads(stream.readline())


def weights(family, flags):
    argv = ["--fresh", "--layers", "2", "--d", "32", "--dff", "64", "--heads", "2", "--pos", "rope"]
    args = normalize_args(parser(family).parse_args(argv + flags), family)
    model = Model(args, vocab=122, seq=18)
    return args.layers * args.loops, sum(p.numel() for p in model.parameters())


def main():
    row = first_test_row()
    chain = row["x"][:-1]
    print("chain:  " + " ".join(str(token) for token in chain) + " =")
    for token in chain:
        print(f"  shuffle {token:3d} is {ALL[token]}")
    answer = IDX[product([ALL[token] for token in chain])]
    print(f"answer: shuffle {answer} (the test file says {row['y']})")
    print()
    for name, family, flags in FAMILIES:
        depth, count = weights(family, flags)
        print(f"{name:<28} depth {depth}  weights {count:,}")


if __name__ == "__main__":
    main()
