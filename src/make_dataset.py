#!/usr/bin/env python3
import collections
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

from durable_io import atomic_json, atomic_write

N = 5
ALL = list(itertools.permutations(range(N)))
IDX = {p: i for i, p in enumerate(ALL)}
IDENT = tuple(range(N))
EQ, PAD, VOCAB = 120, 121, 122
MAX_L = 16
LEVELS = [2, 3, 4, 5, 6, 8, 10, 12, 16]
TRAIN_N = {
    2: 100_000, 3: 80_000, 4: 60_000, 5: 48_000, 6: 40_000,
    8: 32_000, 10: 20_000, 12: 12_000, 16: 8_000,
}
UNIQ_CAP = {2: 12_000}
TEST_PER = 1_000


def compose(p, q):
    # 🟢 This is q o p: apply p first, then q. Iterating it from identity gives
    #    p_L o ... o p_1, the declared sequence convention. S5 is noncommutative.
    return tuple(q[p[i]] for i in range(N))


def product(sequence):
    result = IDENT
    for permutation in sequence:
        result = compose(result, permutation)
    return result


def draw(rng, length, seen, want, tries_per=200):
    out = []
    while len(out) < want:
        for _ in range(tries_per):
            sequence = tuple(rng.randrange(120) for _ in range(length))
            if sequence not in seen:
                seen.add(sequence)
                out.append(sequence)
                break
        else:
            raise RuntimeError(f"L={length}: exhausted after {len(out)}/{want}")
    return out


def row(sequence):
    return {
        "L": len(sequence),
        "x": list(sequence) + [EQ],
        "y": IDX[product([ALL[token] for token in sequence])],
    }


def generate(directory):
    directory = Path(directory)
    # 🔴 Never regenerate into a directory a running trainer or resumed run may read.
    #    Atomic individual files are not an atomic multi-file dataset publication.
    directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(20260905)
    seen = {level: set() for level in LEVELS}
    test = []
    for level in LEVELS:
        test += [row(s) for s in draw(rng, level, seen[level], TEST_PER)]
    rng.shuffle(test)
    train = []
    for level in LEVELS:
        unique_n = min(UNIQ_CAP.get(level, TRAIN_N[level]), TRAIN_N[level])
        unique = [row(s) for s in draw(rng, level, seen[level], unique_n)]
        repeats, remainder = divmod(TRAIN_N[level], unique_n)
        train += unique * repeats + unique[:remainder]
    rng.shuffle(train)

    # 🟢 Preserve the original RNG call order and json.dumps row formatting. This
    #    correction changes reporting, not the sampled rows or composition convention.
    #    Byte-for-byte equality with the existing files must still be checked in execution.
    for name, rows in (("train", train), ("test", test)):
        def writer(stream, rows=rows):
            for record in rows:
                stream.write((json.dumps(record) + "\n").encode("utf-8"))
        atomic_write(directory / f"{name}.jsonl", writer)
    atomic_json(directory / "meta.json", {
        "vocab": VOCAB, "EQ": EQ, "PAD": PAD, "max_L": MAX_L,
        "levels": LEVELS, "train_n": TRAIN_N, "uniq_cap": UNIQ_CAP,
        "test_per_level": TEST_PER,
    })

    counts = collections.Counter(record["L"] for record in train)
    total = len(train)
    print(f"{directory}: train={total:,}, test={len(test):,}")
    for level in LEVELS:
        train_unique = len(seen[level]) - TEST_PER
        # 🔴 seen includes test rows. The old "unique" and "coverage" columns reported
        #    train+test coverage while appearing to describe training coverage.
        print(f"L={level:2d} rows={counts[level]:7d} "
              f"sample_share={counts[level] / total:.1%} "
              f"train_unique={train_unique} "
              f"mean_repeat={counts[level] / train_unique:.3f} "
              f"train_coverage={train_unique / 120**level:.8%}")
    # 🟡 L2 has 12,000 unique rows, repeated 8 or 9 times, not 8,000 repeated 12.5x.
    #    82% is the expected sample/loss-term share at L<=6, NOT a measured gradient share.
    #    Loss agreement with a copy/guess strategy does not prove that strategy was the
    #    only available optimum. Literature equation counts do not certify this recipe.
    print(f"L<=6 sample share: {sum(counts[L] for L in LEVELS if L <= 6) / total:.1%}")
    print(f"legal-label chance CE={math.log(120):.6f}; max sequence allocation={MAX_L + 2}")
    # 🟡 Associativity admits a logarithmic-depth circuit, but that alone does not show
    #    an 8-layer causal transformer will learn it. Do not replace the registered L*
    #    endpoint post hoc if all arms saturate; report censoring and a separately labeled
    #    exploratory sample-efficiency analysis.


def rebuild(directory):
    """Add train.jsonl to a folder that already holds the shipped test split.

    The repository ships test.jsonl and meta.json but not the 19 MB train.jsonl.
    Everything is built again in a fresh folder next to the target. The new files are
    moved in only if the shipped test.jsonl and meta.json are byte-identical to the
    fresh build, so a changed generator can never mix two datasets.
    """
    directory = Path(directory)
    staging = directory.parent / f".{directory.name}.rebuild-{os.getpid()}"
    try:
        generate(staging)
        shipped = [name for name in ("test.jsonl", "meta.json") if (directory / name).exists()]
        if len(shipped) == 1:
            raise SystemExit(f"{directory} holds {shipped[0]} without the other shipped file; "
                             "nothing was changed")
        for name in shipped:
            if (directory / name).read_bytes() != (staging / name).read_bytes():
                raise SystemExit(f"{directory / name} differs from a fresh build; nothing was changed")
        for name in ("train.jsonl", "test.jsonl", "meta.json"):
            os.replace(staging / name, directory / name)
        if shipped:
            print(f"{directory}: added train.jsonl; test.jsonl and meta.json match the shipped files")
        else:
            print(f"{directory}: built train.jsonl, test.jsonl and meta.json")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/dataset_ladder_v2")
    if target.exists():
        rebuild(target)
    else:
        generate(target)
