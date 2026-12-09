"""Shared fixtures: a tiny S5 ladder dataset and a helper that trains in this process.

The trainer is run in-process (trainer_core.run) rather than as a subprocess so that the
lines it executes are measured by pytest-cov.
"""
import json
import random
from pathlib import Path

import pytest

import make_dataset
import trainer_core as tc

TEST_ROWS_PER_LEVEL = 6
TRAIN_ROWS_PER_LEVEL = 12


def write_rows(path, rows):
    path.write_text("".join(json.dumps(record) + "\n" for record in rows))


def build_tiny_dataset(directory):
    """Write a valid dataset with every chain length, small enough for a 4-step run."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    rng = random.Random(7)
    splits = {"test": [], "train": []}
    for level in make_dataset.LEVELS:
        seen = set()
        for name, count in (("test", TEST_ROWS_PER_LEVEL), ("train", TRAIN_ROWS_PER_LEVEL)):
            splits[name] += [make_dataset.row(s) for s in make_dataset.draw(rng, level, seen, count)]
    for name, rows in splits.items():
        write_rows(directory / f"{name}.jsonl", rows)
    (directory / "meta.json").write_text(json.dumps({
        "vocab": make_dataset.VOCAB, "EQ": make_dataset.EQ, "PAD": make_dataset.PAD,
        "max_L": make_dataset.MAX_L, "levels": make_dataset.LEVELS,
    }))
    return directory


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory):
    return build_tiny_dataset(tmp_path_factory.mktemp("data") / "tiny")


class Trainer:
    """Runs trainer_core.run with a tiny CPU configuration inside one work folder."""

    def __init__(self, data, work, family="loop"):
        self.family = family
        self.work = Path(work)
        self.ckpt_dir = self.work / "ck"
        self.out = self.work / "out.json"
        self.base = [
            "--data", str(data), "--batch", "8", "--layers", "2", "--d", "16", "--dff", "32",
            "--heads", "2", "--steps", "4", "--warmup", "2", "--every", "2", "--dev", "cpu",
            "--no-amp", "--no-fused", "--no-compile", "--pos", "rope",
            "--ckpt_dir", str(self.ckpt_dir), "--out", str(self.out),
        ]

    def fresh(self, *extra):
        return tc.run(self.family, [*self.base, "--fresh", *extra])

    def resume(self, *extra, tag="latest"):
        return tc.run(self.family, [*self.base, "--resume", str(self.checkpoint_path(tag)), *extra])

    def checkpoint_path(self, tag="final"):
        return self.ckpt_dir / f"ckpt_{tag}.pt"

    def checkpoint(self, tag="final"):
        return tc.load_checkpoint_snapshot(self.checkpoint_path(tag))[0]

    def result(self):
        return json.loads(self.out.read_text())


@pytest.fixture
def trainer(tiny_data, tmp_path):
    def make(name="run", family="loop"):
        return Trainer(tiny_data, tmp_path / name, family)
    return make
