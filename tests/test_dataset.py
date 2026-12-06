#!/usr/bin/env python3
import collections
import hashlib
import json
import math
from pathlib import Path
import sys

LEVELS = [2, 3, 4, 5, 6, 8, 10, 12, 16]
TRAIN_N = {
    2: 100_000, 3: 80_000, 4: 60_000, 5: 48_000, 6: 40_000,
    8: 32_000, 10: 20_000, 12: 12_000, 16: 8_000,
}


def unrank(rank):
    # 🟢 Factoradic decoding independently reconstructs lexicographic token numbering;
    #    this oracle imports neither itertools.permutations nor the generator.
    remaining = list(range(5))
    result = []
    for size in range(5, 0, -1):
        offset, rank = divmod(rank, math.factorial(size - 1))
        result.append(remaining.pop(offset))
    return result


def rank(permutation):
    remaining = list(range(5))
    result = 0
    for index, value in enumerate(permutation):
        offset = remaining.index(value)
        result += offset * math.factorial(4 - index)
        remaining.pop(offset)
    return result


PERMS = [unrank(token) for token in range(120)]


def label(sequence):
    # 🟢 Follow each individual point through the supplied maps, instead of reproducing
    #    the generator's tuple-composition accumulator.
    destinations = []
    for origin in range(5):
        position = origin
        for token in sequence:
            position = PERMS[token][position]
        destinations.append(position)
    return rank(destinations)


def validate_row(row):
    if not isinstance(row, dict) or not {"L", "x", "y"} <= row.keys():
        raise ValueError("missing row fields")
    L, x, y = row["L"], row["x"], row["y"]
    if type(L) is not int or L not in LEVELS:
        raise ValueError("invalid ladder level")
    if not isinstance(x, list) or len(x) != L + 1 or x[-1] != 120:
        raise ValueError("invalid sequence structure")
    if any(type(token) is not int or not 0 <= token < 120 for token in x[:-1]):
        raise ValueError("invalid permutation token")
    if type(y) is not int or not 0 <= y < 120:
        raise ValueError("invalid label")
    sequence = tuple(x[:-1])
    if label(sequence) != y:
        raise ValueError("label disagrees with apply-in-order convention")
    return L, sequence


def audit(directory):
    directory = Path(directory)
    with open(directory / "meta.json") as stream:
        meta = json.load(stream)
    expected_meta = {
        "vocab": 122, "EQ": 120, "PAD": 121, "max_L": 16,
        "levels": LEVELS, "train_n": {str(k): v for k, v in TRAIN_N.items()},
        "uniq_cap": {"2": 12000}, "test_per_level": 1000,
    }
    if meta != expected_meta:
        raise AssertionError("metadata mismatch")

    # 🟡 Independent implementation reduces shared-code error, not shared-author or
    #    shared-specification error. These hand-worked noncommuting maps anchor convention.
    p = [1, 0, 2, 3, 4]
    q = [0, 2, 1, 3, 4]
    assert PERMS[0] == [0, 1, 2, 3, 4]
    assert [rank(unrank(token)) for token in range(120)] == list(range(120))
    assert label([rank(p), rank(q)]) == rank([2, 0, 1, 3, 4])
    assert label([rank(q), rank(p)]) == rank([1, 2, 0, 3, 4])

    sets = {}
    for split in ("train", "test"):
        by_level = {level: collections.Counter() for level in LEVELS}
        reverse_matches = 0
        first = None
        digest = hashlib.sha256()
        with open(directory / f"{split}.jsonl", "rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                try:
                    row = json.loads(raw)
                    level, sequence = validate_row(row)
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    raise AssertionError(f"{split}:{line_number}: {error}") from error
                first = first or row
                by_level[level][sequence] += 1
                reverse_matches += label(sequence[::-1]) == row["y"]
        for level, counter in by_level.items():
            expected_count = TRAIN_N[level] if split == "train" else 1000
            expected_unique = 12000 if split == "train" and level == 2 else expected_count
            # 🔴 The old oracle printed count/uniqueness mismatches but did not include
            #    them in its exit condition. A truncated or duplicated dataset could pass.
            assert sum(counter.values()) == expected_count, (split, level, "count")
            assert len(counter) == expected_unique, (split, level, "uniqueness")
            if split == "train" and level == 2:
                assert collections.Counter(counter.values()) == {8: 8000, 9: 4000}
            else:
                assert set(counter.values()) == {1}
        sets[split] = {level: set(counter) for level, counter in by_level.items()}
        assert first is not None
        for mutation in (
            dict(first, y=(first["y"] + 1) % 120),
            dict(first, x=[(first["x"][0] + 1) % 120] + first["x"][1:]),
            dict(first, x=[]),
            dict(first, L=True),
        ):
            try:
                validate_row(mutation)
            except ValueError:
                pass
            else:
                raise AssertionError("oracle accepted deliberate corruption")
        print(f"{split}: sha256={digest.hexdigest()} reverse_matches={reverse_matches}")
    for level in LEVELS:
        assert not sets["train"][level] & sets["test"][level], (level, "overlap")


def test_built_dataset_passes_the_audit():
    # Review round 1: the audit above used to run only by hand, never under pytest.
    audit(Path(__file__).resolve().parents[1] / "data" / "dataset_ladder_v2")


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "data/dataset_ladder_v2")
