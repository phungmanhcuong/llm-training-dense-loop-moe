"""The dataset builder must refuse to mix a changed test split with a fresh training split."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "data" / "dataset_ladder_v2"


def build(directory):
    return subprocess.run([sys.executable, str(ROOT / "src" / "make_dataset.py"), str(directory)],
                          capture_output=True, text=True, timeout=600)


def test_refuses_a_changed_test_split(tmp_path):
    target = tmp_path / "dataset_ladder_v2"
    target.mkdir()
    for name in ("meta.json", "test.jsonl"):
        shutil.copy(SHIPPED / name, target / name)
    with open(target / "test.jsonl", "a") as stream:
        stream.write('{"L": 2, "x": [0, 0, 120], "y": 0}\n')

    done = build(target)

    assert done.returncode != 0
    assert "differs from a fresh build" in done.stdout + done.stderr
    assert not (target / "train.jsonl").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["dataset_ladder_v2"]


def test_refuses_a_folder_with_only_one_shipped_file(tmp_path):
    # Review round 1: with test.jsonl missing, the builder used to say both files matched.
    target = tmp_path / "dataset_ladder_v2"
    target.mkdir()
    shutil.copy(SHIPPED / "meta.json", target / "meta.json")

    done = build(target)

    assert done.returncode != 0
    assert "without the other shipped file" in done.stdout + done.stderr
    assert sorted(path.name for path in target.iterdir()) == ["meta.json"]


def test_adds_the_training_split_when_the_test_split_matches(tmp_path):
    target = tmp_path / "dataset_ladder_v2"
    target.mkdir()
    for name in ("meta.json", "test.jsonl"):
        shutil.copy(SHIPPED / name, target / name)

    done = build(target)

    assert done.returncode == 0, done.stdout + done.stderr
    assert (target / "train.jsonl").stat().st_size > 1_000_000
    for name in ("meta.json", "test.jsonl"):
        assert (target / name).read_bytes() == (SHIPPED / name).read_bytes()
