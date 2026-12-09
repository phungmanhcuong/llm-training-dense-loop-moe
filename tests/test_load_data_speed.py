"""load_data builds its tensors in one call per split; it must give what the old per-row build gave."""
import json
import shutil

import pytest
import torch

import trainer_core as tc
from conftest import write_rows
from evaluation import LADDER


def per_row_reference(split, rows, eq, pad, seq):
    """The per-row checks and tensor fills load_data used before, kept as the reference."""
    X = torch.full((len(rows), seq), pad, dtype=torch.long)
    Y = torch.empty(len(rows), dtype=torch.long)
    lengths = torch.empty(len(rows), dtype=torch.long)
    for index, row in enumerate(rows):
        L, x, y = row["L"], row["x"], row["y"]
        if type(L) is not int or L not in LADDER or not isinstance(x, list) or len(x) != L + 1:
            raise ValueError(f"{split}:{index}: invalid length")
        if type(x[-1]) is not int or x[-1] != eq or any(
            type(t) is not int or not 0 <= t < 120 for t in x[:-1]
        ):
            raise ValueError(f"{split}:{index}: invalid input")
        if type(y) is not int or not 0 <= y < 120:
            raise ValueError(f"{split}:{index}: invalid label")
        X[index, :len(x)] = torch.tensor(x)
        Y[index], lengths[index] = y, L
    return X, Y, lengths


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_tensors_equal_the_per_row_build(tiny_data):
    _, data, _, _ = tc.load_data(tiny_data)
    for split in ("train", "test"):
        expected = per_row_reference(split, read_rows(tiny_data / f"{split}.jsonl"), 120, 121, 18)
        for got, want in zip(data[split], expected):
            assert got.dtype == want.dtype and torch.equal(got, want)


BAD_ROWS = [
    {"L": 2, "x": [1, 2, 121], "y": 0},        # wrong end token
    {"L": 2, "x": [1, True, 120], "y": 0},     # a bool is not a token
    {"L": 2, "x": [1, 2.0, 120], "y": 0},      # nor is a float
    {"L": 2, "x": [-1, 2, 120], "y": 0},       # below range
    {"L": 2, "x": [1, 120, 120], "y": 0},      # above range
    {"L": 2, "x": [1, 2, 120], "y": True},     # bool label
    {"L": 2, "x": [1, 2, 120], "y": 120},      # label out of range
    {"L": 2, "x": "ab=", "y": 0},              # not a list
    {"L": 3, "x": [1, 2, 120], "y": 0},        # length disagrees
    {"L": 2, "x": [1, 2, True], "y": 0},       # end token is a bool
]


@pytest.mark.parametrize("bad", BAD_ROWS, ids=[str(i) for i in range(len(BAD_ROWS))])
def test_a_bad_row_gets_the_same_error_as_before(tiny_data, tmp_path, bad):
    broken = tmp_path / "broken"
    shutil.copytree(tiny_data, broken)
    rows = read_rows(broken / "train.jsonl")
    rows.insert(3, bad)
    write_rows(broken / "train.jsonl", rows)
    with pytest.raises(ValueError) as old:
        per_row_reference("train", rows, 120, 121, 18)
    with pytest.raises(ValueError) as new:
        tc.load_data(broken)
    assert str(new.value) == str(old.value)
    assert str(new.value).startswith("train:3: ")


def test_limit_skips_the_checks_of_rows_it_drops(tiny_data, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(tiny_data, broken)
    rows = read_rows(broken / "train.jsonl")
    write_rows(broken / "train.jsonl", [*rows[:5], dict(rows[5], y=999)])
    _, data, _, _ = tc.load_data(broken, limit=5)
    assert len(data["train"][0]) == 5
