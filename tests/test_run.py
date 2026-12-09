"""End-to-end runs of the trainer on a tiny dataset, in this process and on the CPU."""
import runpy
import sys
from pathlib import Path

import pytest
import torch

import trainer_core as tc
from live_control import write_control
from metrics import unpack_bits

from conftest import TEST_ROWS_PER_LEVEL

SRC = Path(__file__).resolve().parents[1] / "src"
TEST_ROWS = TEST_ROWS_PER_LEVEL * len(tc.LADDER)


def save_variant(run, mutate, tag="latest"):
    """Rewrite one checkpoint of a run with a single field changed."""
    checkpoint = run.checkpoint(tag)
    mutate(checkpoint)
    torch.save(checkpoint, run.checkpoint_path(tag))


def states_equal(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def measured(row):
    return {key: row[key] for key in ("step", "loss", "ce", "train_acc", "acc", "item_bits", "grad_norm")}


def test_fresh_dense_run_writes_checkpoints_and_result(trainer):
    run = trainer()

    assert run.fresh() == 0

    assert sorted(path.name for path in run.ckpt_dir.iterdir()) == [
        "ckpt_final.pt", "ckpt_initial.pt", "ckpt_latest.pt"]
    result = run.result()
    assert [row["step"] for row in result["hist"]] == [2, 4]
    assert result["completed_updates"] == 4
    assert result["complete"] is True and result["registered_endpoint_complete"] is True
    assert result["stopped"] is False
    assert result["scientific_identity"] == {"initialization": "cold"}
    assert result["final_L_star"] == result["hist"][-1]["L_star"]
    last = result["hist"][-1]
    assert sorted(last["acc"]) == sorted(str(level) for level in tc.LADDER)
    assert len(unpack_bits(last["item_bits"], TEST_ROWS)) == TEST_ROWS
    assert last["router"]["per_application"] == []
    final = run.checkpoint()
    assert final["step"] == 4 and final["runtime"]["steps"] == 4
    assert run.checkpoint("initial")["step"] == 0


def test_periodic_checkpoint_and_evaluation_after_the_last_update(trainer):
    # --every 3 with 4 steps evaluates at 3 and at the endpoint 4; --ckpt_every 3 keeps step 3.
    run = trainer()

    assert run.fresh("--every", "3", "--ckpt_every", "3", "--act_ckpt", "--bucket") == 0

    assert run.checkpoint_path("3").exists()
    assert [row["step"] for row in run.result()["hist"]] == [3, 4]


def test_stopped_run_gets_an_evaluation_only_row_on_resume(trainer):
    # A run stopped at step 1 is resumed with its stop still in force: no update is made,
    # and the endpoint is evaluated without training statistics.
    run = trainer()
    assert run.fresh("--interrupt_after", "1") == 75
    save_variant(run, lambda ck: ck["hist"].clear())
    save_variant(run, lambda ck: ck["runtime"].update(stop_requested=True))

    assert run.resume("--interrupt_after", "1") == 0

    row = run.result()["hist"][-1]
    assert row["evaluation_only"] is True and row["step"] == 1
    assert run.result()["stopped"] is True and run.result()["complete"] is False


@pytest.mark.parametrize("script, extra", [
    ("train_loop.py", ["--loops", "2", "--pos", "learned", "--loop_norm", "end"]),
    ("train_moe.py", ["--experts", "4", "--topk", "2", "--dispatch", "sparse_eager"]),
])
def test_entry_points_train_their_family(trainer, monkeypatch, script, extra):
    family = "moe" if script == "train_moe.py" else "loop"
    run = trainer(family=family)
    monkeypatch.setattr(sys, "argv", [script, *run.base, "--fresh", *extra])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SRC / script), run_name="__main__")

    assert exit_info.value.code == 0
    result = run.result()
    assert result["args"]["family"] == family
    assert set(result["source_hashes"]) >= {
        script, "trainer_core.py", "model.py", "cli.py", "evaluation.py", "provenance.py",
    }
    assert ("moe_block.py" in result["source_hashes"]) == (family == "moe")
    applications = result["hist"][-1]["router"]["per_application"]
    assert len(applications) == (1 if family == "moe" else 0)
    for record in applications:
        assert record["n_tokens"] == TEST_ROWS * 18
        assert sum(record["counts"]) == 2 * record["n_tokens"]


def test_resume_continues_the_same_trajectory(trainer):
    whole, split = trainer("whole"), trainer("split")
    assert whole.fresh() == 0

    assert split.fresh("--interrupt_after", "2") == 75
    assert split.checkpoint("latest")["step"] == 2
    assert split.resume("--interrupt_after", "2") == 0

    assert states_equal(whole.checkpoint()["model"], split.checkpoint()["model"])
    assert [measured(row) for row in split.result()["hist"]] == [
        measured(row) for row in whole.result()["hist"]]
    final = split.checkpoint()
    assert final["sched"]["last_epoch"] == 4
    assert final["run_id"] == split.checkpoint("initial")["run_id"]
    segments = final["execution_segments"]
    assert [segment["start_completed_updates"] for segment in segments] == [0, 2]
    assert segments[1]["parent_checkpoint_sha256"] is not None


def test_live_control_changes_lr_then_stops_and_retires_both_requests(trainer, monkeypatch):
    run = trainer()
    mail = {1: {"lr": 1e-4}, 2: {"stop": True}}
    real = tc.apply_control

    def publish_then_apply(path, step, *rest):
        if step in mail:
            write_control(path, mail[step])
        return real(path, step, *rest)

    monkeypatch.setattr(tc, "apply_control", publish_then_apply)

    assert run.fresh("--every", "1") == 0

    final = run.checkpoint()
    controls = [row for row in final["hist"] if "control_request_id" in row]
    assert [row["control_change"] for row in controls] == [
        {"lr": {"from": 3e-4, "to": 1e-4}}, {"stop": True}]
    assert final["step"] == 2 and final["stopped"] is True
    assert final["complete"] is False and final["registered_endpoint_complete"] is False
    assert final["runtime"] == {"lr": 1e-4, "steps": 4, "stop_requested": True}
    assert final["final_L_star"] == final["hist"][-2]["L_star"]
    retired = sorted(path.name for path in run.ckpt_dir.glob("control.json.applied_*"))
    assert retired == sorted(
        f"control.json.applied_{row['step']}.{row['control_request_id']}" for row in controls)
    assert not list(run.ckpt_dir.glob("control.json.pending.*"))
    assert not (run.ckpt_dir / "control.json").exists()


def test_benchmark_mode_times_steps_and_writes_nothing(trainer, capsys):
    run = trainer()

    assert run.fresh("--bench", "3", "--bench_skip", "1") == 0

    printed = capsys.readouterr().out
    assert "BENCH warmup 1 steps" in printed
    assert "over 2 post-warmup intervals" in printed
    assert not run.out.exists() and list(run.ckpt_dir.iterdir()) == []


def test_fresh_run_refuses_to_overwrite_or_inherit_artifacts(trainer):
    done = trainer("done")
    assert done.fresh() == 0
    with pytest.raises(FileExistsError, match="overwrite existing run artifacts"):
        done.fresh()

    mailbox = trainer("mailbox")
    write_control(mailbox.ckpt_dir / "control.json", {"stop": True})
    with pytest.raises(FileExistsError, match="pre-existing control artifacts"):
        mailbox.fresh()


def test_device_checks(trainer):
    with pytest.raises(ValueError, match="use --no-fused"):
        trainer("fused").fresh("--fused")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
            trainer("cuda").fresh("--dev", "cuda")


@pytest.mark.parametrize("mutate, extra, message", [
    (lambda ck: ck.update(schema=2), [], "checkpoint schema mismatch"),
    (lambda ck: None, ["--seed", "5"], "resume provenance mismatch: launch_config"),
    (lambda ck: ck.update(dataset_hashes={}), [], "resume provenance mismatch: dataset_hashes"),
    (lambda ck: ck.update(scientific_identity={"initialization": "other"}), [],
     "scientific initialization identity mismatch"),
    (lambda ck: ck.update(step=-1), [], "invalid completed-update count"),
    (lambda ck: ck.update(step=99), [], "past the requested runtime endpoint"),
    (lambda ck: ck["execution_segments"][-1]["environment"].update(torch="0.0"), [],
     "execution environment changed"),
])
def test_resume_refuses_a_checkpoint_that_does_not_match(trainer, mutate, extra, message):
    run = trainer()
    assert run.fresh("--interrupt_after", "2") == 75
    save_variant(run, mutate)

    with pytest.raises(ValueError, match=message):
        run.resume("--interrupt_after", "2", *extra)


def test_declared_environment_change_is_recorded_as_a_migration(trainer):
    run = trainer()
    assert run.fresh("--interrupt_after", "2") == 75
    save_variant(run, lambda ck: ck["execution_segments"][-1]["environment"].update(torch="0.0"))

    assert run.resume("--interrupt_after", "2", "--allow_environment_change") == 0

    result = run.result()
    assert result["cohort"] == "environment-migration"
    assert result["execution_segments"][-1]["environment_change_declared"] is True


def test_warm_start_copies_parent_weights_into_a_new_trajectory(trainer, capsys):
    parent, child = trainer("parent"), trainer("child")
    assert parent.fresh() == 0
    parent_path = parent.checkpoint_path()
    digest = tc.sha256_file(parent_path)
    warm = ["--warm_from", str(parent_path), "--loops", "2", "--seed", "7"]

    assert child.fresh(*warm, "--warm_parent_sha256", digest, "--interrupt_after", "2") == 75

    initial = child.checkpoint("initial")
    assert states_equal(initial["model"], parent.checkpoint()["model"])
    record = initial["warm_start"]
    assert record["parent_sha256"] == digest
    assert record["changed_launch_keys"] == ["loops", "seed"]
    assert record["tensors_loaded"] == len(initial["model"])
    assert initial["scientific_identity"] == {
        "initialization": "weights-only-warm", "parent_sha256": digest,
        "warm_record_sha256": record["record_sha256"]}
    assert initial["step"] == 0 and initial["hist"] == []

    # A resume checks the named parent again; with the parent gone it needs the pinned digest.
    with pytest.raises(ValueError, match="resume expected parent differs"):
        child.resume(*warm, "--warm_parent_sha256", "0" * 64, "--interrupt_after", "2")
    with pytest.raises(ValueError, match="resume warm-start provenance mismatch"):
        child.resume("--loops", "2", "--seed", "7", "--interrupt_after", "2")
    parent_path.unlink()
    with pytest.raises(ValueError, match="absent warm parent on resume requires"):
        child.resume(*warm, "--interrupt_after", "2")
    capsys.readouterr()
    assert child.resume(*warm, "--warm_parent_sha256", digest, "--interrupt_after", "2") == 0
    assert "parent absent; verified expected digest" in capsys.readouterr().out
    assert child.result()["warm_start"] == child.checkpoint("initial")["warm_start"]


def test_warm_resume_refuses_a_different_parent_file(trainer):
    parent, child = trainer("parent"), trainer("child")
    assert parent.fresh() == 0
    warm = ["--warm_from", str(parent.checkpoint_path()), "--loops", "2"]
    assert child.fresh(*warm, "--interrupt_after", "2") == 75
    save_variant(parent, lambda ck: ck.update(cohort="edited"), tag="final")

    with pytest.raises(ValueError, match="names a DIFFERENT parent"):
        child.resume(*warm, "--interrupt_after", "2")


def test_cold_checkpoint_cannot_be_resumed_as_warm(trainer):
    parent, child = trainer("parent"), trainer("child")
    assert parent.fresh() == 0
    assert child.fresh("--interrupt_after", "2") == 75

    with pytest.raises(ValueError, match="resume warm-start provenance mismatch"):
        child.resume("--warm_from", str(parent.checkpoint_path()), "--interrupt_after", "2")
