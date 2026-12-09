"""The scorer command line, the release export, the dataset builder and the small helper modules."""
import json
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import durable_io
import live_control
import make_dataset
import moe_block
import score_model
import trainer_core as tc

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def moe_checkpoint(trainer):
    run = trainer(family="moe")
    run.fresh("--experts", "4", "--topk", "2")
    return run.checkpoint_path()


def test_score_command_prints_and_writes_moe_scores(moe_checkpoint, tiny_data, tmp_path, monkeypatch,
                                                    capsys):
    # A model trained under torch.compile saves "_orig_mod." names; the scorer must accept them.
    checkpoint = tc.load_checkpoint_snapshot(moe_checkpoint)[0]
    checkpoint["model"] = {"_orig_mod." + name: value for name, value in checkpoint["model"].items()}
    compiled = tmp_path / "compiled.pt"
    torch.save(checkpoint, compiled)
    scores = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", [
        "score_model.py", str(compiled), "--data", str(tiny_data), "--json", str(scores)])
    capsys.readouterr()

    score_model.main()

    lines = capsys.readouterr().out.splitlines()
    result = json.loads(scores.read_text())
    assert lines[0] == f"compiled.pt: MoE, step 4, {result['parameters']:,} parameters"
    assert lines[1].split() == ["chain", "length", *(str(level) for level in tc.LADDER)]
    assert lines[4].startswith("  router: 1 expert blocks, fewest effective experts")
    assert result["family"] == "moe" and result["experts"] == 4
    assert list(result["accuracy"]) == [str(level) for level in tc.LADDER]
    assert result == score_model.score(moe_checkpoint, tiny_data) | {"model": "compiled.pt"}
    assert set(result["router"][0]) == {"effective_experts", "idle_experts", "largest_share"}


@pytest.mark.parametrize("loops, kind", [("1", "dense"), ("2", "looped")])
def test_score_names_dense_and_looped_models(trainer, tiny_data, loops, kind):
    run = trainer()
    run.fresh("--loops", loops)

    result = score_model.score(run.checkpoint_path(), tiny_data)

    assert (result["kind"], result["family"], result["router"]) == (kind, "loop", [])
    last = run.result()["hist"][-1]
    assert result["accuracy"] == {level: round(value, 4) for level, value in last["acc"].items()}
    assert result["L_star"] == last["L_star"]


def test_export_release_scores_the_exported_files(moe_checkpoint, tiny_data, tmp_path, monkeypatch):
    pytest.importorskip("numpy")  # safetensors needs it to write a file
    pytest.importorskip("safetensors")
    out = tmp_path / "release"
    monkeypatch.setattr(sys, "argv", [
        "export_release.py", str(moe_checkpoint), str(out), "--made-from", "a test run",
        "--data", str(tiny_data)])

    runpy.run_path(str(ROOT / "scripts" / "export_release.py"), run_name="__main__")

    assert sorted(path.name for path in out.iterdir()) == [
        "config.json", "model.safetensors", "scores.json"]
    config = json.loads((out / "config.json").read_text())
    assert config["family"] == "moe" and config["experts"] == 4 and "loops" not in config
    assert config["made_from"] == "a test run" and config["training"]["seed"] == 1337
    scores = json.loads((out / "scores.json").read_text())
    assert scores == score_model.score(out, tiny_data)
    assert scores["accuracy"] == score_model.score(moe_checkpoint, tiny_data)["accuracy"]


@pytest.fixture
def small_builder(monkeypatch):
    """The real dataset builder, with every split cut down to a handful of rows."""
    monkeypatch.setattr(make_dataset, "TEST_PER", 5)
    monkeypatch.setattr(make_dataset, "TRAIN_N", {level: 20 for level in make_dataset.LEVELS})
    monkeypatch.setattr(make_dataset, "UNIQ_CAP", {2: 8})


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_generate_builds_disjoint_splits_with_correct_labels(small_builder, tmp_path, capsys):
    target = tmp_path / "built"

    make_dataset.generate(target)

    train, test = read_rows(target / "train.jsonl"), read_rows(target / "test.jsonl")
    assert len(test) == 5 * 9 and len(train) == 20 * 9
    assert not {tuple(row["x"]) for row in train} & {tuple(row["x"]) for row in test}
    assert len({tuple(row["x"]) for row in train if row["L"] == 2}) == 8
    for record in train + test:
        assert record == make_dataset.row(record["x"][:-1])
    assert json.loads((target / "meta.json").read_text())["test_per_level"] == 5
    assert "L<=6 sample share: 55.6%" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        make_dataset.generate(target)


def test_composition_applies_the_first_permutation_first():
    swap01, swap12 = (1, 0, 2, 3, 4), (0, 2, 1, 3, 4)
    assert make_dataset.compose(swap01, swap12) == (2, 0, 1, 3, 4)
    assert make_dataset.product([swap01, swap12]) == (2, 0, 1, 3, 4)
    assert make_dataset.product([swap12, swap01]) == (1, 2, 0, 3, 4)
    assert make_dataset.product([]) == make_dataset.IDENT
    tokens = [make_dataset.IDX[swap01], make_dataset.IDX[swap12]]
    assert make_dataset.row(tokens) == {
        "L": 2, "x": [*tokens, 120], "y": make_dataset.IDX[(2, 0, 1, 3, 4)]}


def test_draw_never_repeats_and_reports_exhaustion():
    seen = set()
    drawn = make_dataset.draw(random.Random(1), 1, seen, 120, tries_per=10_000)
    assert len(set(drawn)) == 120 and seen == set(drawn)
    with pytest.raises(RuntimeError, match="L=1: exhausted after 0/1"):
        make_dataset.draw(random.Random(1), 1, seen, 1)


def staging_folders(directory):
    return [path.name for path in directory.iterdir() if ".rebuild-" in path.name]


def test_rebuild_adds_training_split_only_to_a_matching_folder(small_builder, tmp_path, capsys):
    reference = tmp_path / "reference"
    make_dataset.generate(reference)
    shipped = tmp_path / "shipped"
    shipped.mkdir()
    for name in ("test.jsonl", "meta.json"):
        (shipped / name).write_bytes((reference / name).read_bytes())

    make_dataset.rebuild(shipped)

    assert (shipped / "train.jsonl").read_bytes() == (reference / "train.jsonl").read_bytes()
    assert "added train.jsonl" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.mkdir()
    make_dataset.rebuild(empty)
    assert "built train.jsonl, test.jsonl and meta.json" in capsys.readouterr().out
    assert staging_folders(tmp_path) == []


def test_rebuild_changes_nothing_in_a_partial_or_different_folder(small_builder, tmp_path):
    reference = tmp_path / "reference"
    make_dataset.generate(reference)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "meta.json").write_bytes((reference / "meta.json").read_bytes())
    with pytest.raises(SystemExit, match="without the other shipped file"):
        make_dataset.rebuild(partial)
    assert [path.name for path in partial.iterdir()] == ["meta.json"]

    different = tmp_path / "different"
    different.mkdir()
    (different / "meta.json").write_bytes((reference / "meta.json").read_bytes())
    (different / "test.jsonl").write_text('{"L": 2, "x": [0, 0, 120], "y": 0}\n')
    with pytest.raises(SystemExit, match="differs from a fresh build"):
        make_dataset.rebuild(different)
    assert sorted(path.name for path in different.iterdir()) == ["meta.json", "test.jsonl"]
    assert staging_folders(tmp_path) == []


def one_expert_router(dispatch):
    """Two experts, top-1, with a router that sends every positive input to expert 0."""
    torch.manual_seed(5)
    module = moe_block.MoEFFN(4, 8, experts=2, topk=1, dispatch=dispatch).double()
    with torch.no_grad():
        module.router.weight.copy_(torch.tensor([[5.0] * 4, [-5.0] * 4]))
    return module


def test_sparse_dispatch_skips_an_idle_expert_and_matches_static():
    x = torch.rand(2, 3, 4, dtype=torch.double) + 0.1
    static, sparse = one_expert_router("static"), one_expert_router("sparse_eager")

    out_static, out_sparse = static(x), sparse(x)
    out_sparse.sum().backward()

    torch.testing.assert_close(out_sparse, out_static)
    assert sparse.last["counts"].tolist() == [6.0, 0.0]
    assert sparse.fc1[1].weight.grad is None and sparse.fc1[0].weight.grad is not None
    stats = sparse.stats()
    assert (stats["dead"], stats["max_share"], stats["n_tokens"]) == (1, 1.0, 6)
    assert stats["effective_experts"] == pytest.approx(1.0)


def test_moe_argument_checks():
    for arguments in ((2, 3), (2, 0), (2.0, 1)):
        with pytest.raises(ValueError):
            moe_block.aux_bounds(*arguments)
    with pytest.raises(ValueError):
        moe_block.sink_reference(2, 3)
    assert moe_block.sink_reference(8, 2) == pytest.approx(8 / 14)
    with pytest.raises(ValueError, match="topk"):
        moe_block.MoEFFN(4, 8, experts=2, topk=3)
    with pytest.raises(ValueError, match="dispatch"):
        moe_block.MoEFFN(4, 8, dispatch="dynamic")
    with pytest.raises(ValueError, match="empty router diagnostic"):
        moe_block.summarize_router(torch.zeros(2), 0.0, 4)
    assert moe_block.summarize_router(torch.tensor([3.0]), 3.0, 3)["prob_lift"] == 1.0


def test_atomic_write_keeps_the_old_file_when_the_writer_fails(tmp_path):
    target = tmp_path / "state.json"
    durable_io.atomic_json(target, {"step": 1})

    def failing(stream):
        stream.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        durable_io.atomic_write(target, failing)
    with pytest.raises(ValueError):
        durable_io.atomic_json(target, {"loss": float("nan")})

    assert json.loads(target.read_text()) == {"step": 1}
    assert [path.name for path in tmp_path.iterdir()] == ["state.json"]


def test_durable_rename_syncs_both_folders_when_they_differ(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "file").write_text("x")
    synced = []
    monkeypatch.setattr(durable_io, "fsync_directory", synced.append)

    durable_io.durable_rename(tmp_path / "a" / "file", tmp_path / "b" / "file")

    assert (tmp_path / "b" / "file").read_text() == "x"
    assert synced == [tmp_path / "b", tmp_path / "a"]


def control_state(lr_schedule=True):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([parameter], lr=9e-5)
    sched = (torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0) if lr_schedule
             else torch.optim.lr_scheduler.StepLR(opt, 10))
    return opt, sched, SimpleNamespace(lr=9e-5, steps=100, stop_requested=False)


def quiet(*args, **kwargs):
    """A log sink for apply_control."""


@pytest.mark.parametrize("text", ["[1, 2]", '{"payload": {}}', '{"payload": {"lr": "1e-4"}}',
                                  '{"payload": {"lr": 1}}', '{"payload": {"speed": 2}}'])
def test_unusable_control_file_is_kept_as_rejected(tmp_path, text):
    path = tmp_path / "control.json"
    path.write_text(text)
    opt, sched, args = control_state()
    hist = []

    assert live_control.apply_control(path, 5, opt, sched, args, hist, log=quiet) is None

    assert hist == [] and args.lr == 9e-5
    assert [p.read_text() for p in tmp_path.glob("control.json.rejected.*")] == [text]


def test_live_lr_change_needs_a_matching_lambda_schedule(tmp_path):
    path = tmp_path / "control.json"
    opt, sched, args = control_state(lr_schedule=False)
    live_control.write_control(path, {"lr": 1e-5})
    with pytest.raises(TypeError, match="require LambdaLR"):
        live_control.apply_control(path, 5, opt, sched, args, [], log=quiet)

    other = tmp_path / "other" / "control.json"
    opt, sched, args = control_state()
    sched.lr_lambdas = sched.lr_lambdas * 2
    live_control.write_control(other, {"lr": 1e-5})
    with pytest.raises(ValueError, match="group mismatch"):
        live_control.apply_control(other, 5, opt, sched, args, [], log=quiet)


def test_consume_control_requires_the_exact_receipt(tmp_path):
    live_control.consume_control(None, 5)
    with pytest.raises(TypeError):
        live_control.consume_control("control.json", 5)
    wrong = live_control.ControlReceipt("abc", str(tmp_path / "control.json.pending.xyz"), False)
    with pytest.raises(ValueError, match="receipt/path mismatch"):
        live_control.consume_control(wrong, 5)
    gone = live_control.ControlReceipt("abc", str(tmp_path / "control.json.pending.abc"), False)
    with pytest.raises(FileNotFoundError):
        live_control.consume_control(gone, 5)
    (tmp_path / "control.json.applied_5.abc").write_text("{}")
    live_control.consume_control(gone, 5)


def test_control_command_line_publishes_one_request(tmp_path, monkeypatch, capsys):
    path = tmp_path / "ck" / "control.json"
    monkeypatch.setattr(sys, "argv", ["live_control.py", str(path), '{"stop": true}'])

    runpy.run_path(str(ROOT / "src" / "live_control.py"), run_name="__main__")

    envelope = json.loads(path.read_text())
    assert envelope == {"request_id": capsys.readouterr().out.strip(), "payload": {"stop": True}}
