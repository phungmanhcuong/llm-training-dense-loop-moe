# 🟡 These are proposed executable controls, not results of this review.
# The supplied passing transcript belongs to the earlier test, not this revision.
#
# 🔴 The earlier max|dW| < 1e-2 criterion did not establish exact initial loading.
# One AdamW update at a small LR normally moves weights little, and this tolerance
# can hide an omitted bias, a missed norm, or a small scaling/partial-load error.
# Compare EVERY parameter and buffer in ckpt_initial.pt exactly instead.
#
# 🔴 --interrupt_after 0 disables interruption. It never made W2step0 a zero-update
# run. The production trainer already writes a genuine initial checkpoint.
#
# 🟡 Different parent/child seeds are useful for detecting a complete no-op loader,
# but their large cold/warm separation mainly measures different random initializations,
# not evidence that the parent's learned updates arrived. Test those updates directly.

import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from cli import normalize_args, parser
from model import Model
from provenance import changed_keys, sha256_file, source_manifest
from trainer_core import effective_config, load_data, plain_state, warm_start_from

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data" / "dataset_ladder_v2"
TINY = [
    "--data", str(DATA), "--limit", "128", "--batch", "8",
    "--layers", "2", "--d", "32", "--dff", "64", "--heads", "2",
    "--steps", "4", "--warmup", "2", "--every", "2", "--ckpt_every", "1000000",
    "--dev", "cpu", "--no-amp", "--no-fused", "--no-compile", "--no-bucket",
    "--pos", "rope", "--loop_norm", "end",
]
CHILD = ["--loops", "2", "--init_depth", "8", "--seed", "1337"]


def without(flags, *names):
    """Drop a --flag and its value from an argv list.

    🔴 The reviewed version passed TINY straight to parser("moe"). TINY carries
    --loop_norm end, which parser() adds ONLY for family "loop", so the whole file
    died at import-time argparse with
        error: unrecognized arguments: --loop_norm end
    and not one control ran. Loop-only flags are --loop_norm, --init_depth, --damp,
    --damp_compensate and --cot; --loops itself is shared by both families.
    """
    out, skip = [], False
    for token in flags:
        if skip:
            skip = False
            continue
        if token in names:
            skip = True
            continue
        out.append(token)
    return out


MOE_TINY = without(TINY, "--loop_norm")


def train(work, tag, extra, expected_code=0):
    ck = work / f"ck_{tag}"
    out = work / f"{tag}.json"
    command = [
        sys.executable, str(SRC / "train_loop.py"), *TINY,
        "--ckpt_dir", str(ck), "--out", str(out), *extra,
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, cwd=ROOT, timeout=900
    )
    if expected_code is not None and done.returncode != expected_code:
        raise AssertionError(
            f"{tag}: expected rc={expected_code}, got {done.returncode}\n"
            f"{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
        )
    return done, ck, out


def checkpoint(ck, tag="final"):
    return torch.load(ck / f"ckpt_{tag}.pt", map_location="cpu", weights_only=False)


def assert_tree_equal(actual, expected, path="root"):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), path
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, path
        assert torch.equal(actual, expected), path
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key in expected:
            assert_tree_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for index, value in enumerate(expected):
            assert_tree_equal(actual[index], value, f"{path}[{index}]")
    else:
        assert actual == expected, path


def assert_state_equal(actual, expected):
    assert_tree_equal(plain_state(actual), plain_state(expected), "model")


def must_detect_state_change(actual, expected, name):
    try:
        assert_state_equal(actual, expected)
    except AssertionError:
        return
    raise AssertionError(f"exact-state oracle missed control: {name}")


def refusal(done, reason):
    # 🔴 Nonzero status alone can mean an unrelated import, dataset, timeout, or
    # launch-config failure. Require the specific mechanism's diagnostic too.
    assert done.returncode != 0, done.stdout
    assert reason in done.stderr, done.stderr[-3000:]


def save_variant(work, name, parent, mutate):
    variant = copy.deepcopy(parent)
    mutate(variant)
    path = work / f"{name}.pt"
    torch.save(variant, path)
    return path


def main():
    # 🟢 TemporaryDirectory also cleans up after a failed assertion.
    with tempfile.TemporaryDirectory(prefix="warm_") as directory:
        work = Path(directory)

        _, ck_a, _ = train(work, "A", [
            "--fresh", "--loops", "1", "--init_depth", "8",
            "--seed", "4243", "--steps", "40", "--warmup", "5",
        ])
        parent = checkpoint(ck_a)
        parent_initial = checkpoint(ck_a, "initial")
        pfile = ck_a / "ckpt_final.pt"
        pin = sha256_file(pfile)
        assert parent["step"] == 40
        assert parent["complete"] and parent["registered_endpoint_complete"]
        assert parent["opt"]["state"]
        must_detect_state_change(parent["model"], parent_initial["model"], "trained parent")
        warm_flags = ["--warm_from", str(pfile), "--warm_parent_sha256", pin]

        _, ck_w, out_w = train(work, "W2", ["--fresh", *CHILD, *warm_flags])
        child = checkpoint(ck_w)
        initial = checkpoint(ck_w, "initial")
        record = child["warm_start"]
        assert record["parent_run_id"] == parent["run_id"]
        assert child["run_id"] != parent["run_id"]
        assert record["parent_sha256"] == pin
        assert record["parent_completed_updates"] == 40
        assert record["changed_launch_keys"] == changed_keys(
            parent["launch_config"], child["launch_config"]
        )
        assert "loops" in record["changed_launch_keys"]
        assert record["tensors_loaded"] == len(plain_state(parent["model"]))
        assert child["execution_segments"][0]["start_completed_updates"] == 0
        assert json.loads(out_w.read_text())["warm_start"] == record

        # 🟢 Direct, exact loading evidence: no optimizer update lies between the
        # transfer and this comparison, and buffers are included.
        assert_state_equal(initial["model"], parent["model"])
        must_detect_state_change(
            initial["model"], parent_initial["model"], "parent's trained updates"
        )
        assert initial["step"] == initial["completed_updates"] == 0
        assert initial["hist"] == [] and initial["grok_step"] is None
        assert initial["opt"]["state"] == {}

        _, ck_c, _ = train(work, "COLD", ["--fresh", *CHILD])
        cold_initial = checkpoint(ck_c, "initial")
        # 🟢 Warm and cold use identical child launch settings, optimizer initialization,
        # and RNG streams; only the warm run replaces model tensors.
        assert initial["launch_config"] == cold_initial["launch_config"]
        assert initial["scientific_identity"] != cold_initial["scientific_identity"]
        for key in ("opt", "sched", "gen", "torch_rng", "cuda_rng", "python_rng", "runtime"):
            assert_tree_equal(initial[key], cold_initial[key], key)
        must_detect_state_change(initial["model"], cold_initial["model"], "no-op load")
        must_detect_state_change(child["model"], initial["model"], "child update execution")

        # 🔴 Validate the ORACLE against small omissions which the old 1e-2 tolerance
        # would accept, including a non-parameter positional buffer.
        for key in ("layers.0.n1.bias", "layers.0.fc2.weight", "rope_cos"):
            altered = {name: value.clone() for name, value in initial["model"].items()}
            altered[key].view(-1)[0] += 1e-4
            must_detect_state_change(altered, parent["model"], key)

        # 🟢 W1-vs-W2 changed keys must be computed BETWEEN THE CHILDREN. Each child's
        # warm record instead describes changes from its parent.
        _, ck_w1, _ = train(work, "W1", [
            "--fresh", *CHILD, "--loops", "1", *warm_flags,
        ])
        w1_initial = checkpoint(ck_w1, "initial")
        assert changed_keys(
            w1_initial["launch_config"], initial["launch_config"]
        ) == ["loops"]
        assert_state_equal(w1_initial["model"], initial["model"])
        assert w1_initial["warm_start"]["parent_sha256"] == record["parent_sha256"]

        # 🟢 init_depth consumes the same number of RNG draws and is overwritten.
        # This tests identical initial state/RNG, not a promise about bitwise GPU runs.
        _, ck_ki, _ = train(work, "KI_control", [
            "--fresh", *CHILD, "--init_depth", "64", *warm_flags,
        ])
        ki_initial = checkpoint(ck_ki, "initial")
        assert_state_equal(ki_initial["model"], initial["model"])
        assert_tree_equal(ki_initial["torch_rng"], initial["torch_rng"])
        assert_tree_equal(ki_initial["gen"], initial["gen"])

        done, _, _ = train(work, "badwidth", [
            "--fresh", *CHILD, *warm_flags, "--d", "64",
        ], expected_code=None)
        refusal(done, "warm-start model shape mismatch")

        # 🔴 Alter serialization whitespace, not labels or row identity. This creates
        # byte-different data with identical valid semantics and exact metadata schema.
        # Explicitly call load_data so "loads otherwise" is tested, not merely asserted.
        twin = work / "dataset_twin"
        shutil.copytree(DATA, twin)
        train_path = twin / "train.jsonl"
        original_bytes = train_path.read_bytes()
        train_path.write_bytes(b" " + original_bytes)
        _, twin_data, twin_hashes, _ = load_data(twin, 128)
        _, original_data, original_hashes, _ = load_data(DATA, 128)
        assert twin_hashes["train.jsonl"] != original_hashes["train.jsonl"]
        assert_tree_equal(twin_data, original_data)
        done, _, _ = train(work, "baddata", [
            "--fresh", *CHILD, *warm_flags, "--data", str(twin),
        ], expected_code=None)
        refusal(done, "warm-start parent was trained on a different dataset")

        done, _, _ = train(work, "nosuch", [
            "--fresh", *CHILD, "--warm_from", str(work / "nope.pt"),
        ], expected_code=None)
        refusal(done, "--warm_from parent not found")

        wrong_pin = "0" * 64 if pin != "0" * 64 else "1" * 64
        done, _, _ = train(work, "wrongpin", [
            "--fresh", *CHILD, "--warm_from", str(pfile),
            "--warm_parent_sha256", wrong_pin,
        ], expected_code=None)
        refusal(done, "checkpoint does not match expected parent sha256")

        # 🟢 Name/shape-compatible artifacts are not necessarily completed parents.
        incomplete = save_variant(
            work, "incomplete", parent,
            lambda value: value.update(complete=False, registered_endpoint_complete=False),
        )
        done, _, _ = train(work, "unfinished_parent", [
            "--fresh", *CHILD, "--warm_from", str(incomplete),
        ], expected_code=None)
        refusal(done, "warm-start parent is not a completed registered endpoint")

        # 🟢 Same tensor shapes with a changed floating dtype are explicitly refused.
        wrong_dtype = save_variant(
            work, "wrong_dtype", parent,
            lambda value: value["model"].update(
                {"head.weight": value["model"]["head.weight"].double()}
            ),
        )
        done, _, _ = train(work, "dtype", [
            "--fresh", *CHILD, "--warm_from", str(wrong_dtype),
        ], expected_code=None)
        refusal(done, "warm-start model dtype mismatch")

        # 🟢 Directly exercise the cross-family dense parent path; the subprocess
        # parent above is Loop-family and therefore cannot by itself certify this path.
        moe_args = normalize_args(parser("moe").parse_args([
            *MOE_TINY, "--fresh", "--loops", "1", "--experts", "1",
        ]), "moe")
        moe = Model(moe_args, 122, 18)
        dense_loop_args = normalize_args(parser("loop").parse_args([
            *TINY, "--fresh", "--loops", "1",
        ]), "loop")
        dense_loop = Model(dense_loop_args, 122, 18)
        dense_loop.load_state_dict(moe.state_dict(), strict=True)
        tokens = torch.tensor([[1, 2, 120, 121], [4, 6, 120, 121]])
        with torch.no_grad():
            assert torch.equal(moe(tokens)[0], dense_loop(tokens)[0])
        # 🟡 This checks this revision's E=1 path, not the unavailable historical
        # arm-A executable. Its cross-version functional parity remains a release gate.

        # 🟢 Source changes are recorded and permitted, not silently ignored.
        # A synthetic manifest exercises policy without editing imported live source.
        source_variant = save_variant(
            work, "source_variant", parent,
            lambda value: value["source_hashes"].update({"trainer_core.py": "f" * 64}),
        )
        target_args = normalize_args(parser("loop").parse_args(
            [*TINY, "--fresh", *CHILD]
        ), "loop")
        target = Model(target_args, 122, 18)
        synthetic_record = warm_start_from(
            source_variant, target, effective_config(target_args),
            original_hashes, source_manifest("loop"),
        )
        assert not synthetic_record["source_hashes_match"]
        assert "trainer_core.py" in synthetic_record["changed_common_source_files"]
        assert_state_equal(target.state_dict(), parent["model"])

        # 🟢 A deliberately disabled production load must fail the exact-state oracle.
        # This is a mutation control on the mechanism, not just another distance ratio.
        no_load_target = Model(target_args, 122, 18)
        with patch.object(no_load_target, "load_state_dict", return_value=None):
            warm_start_from(
                pfile, no_load_target, effective_config(target_args),
                original_hashes, source_manifest("loop"),
            )
        must_detect_state_change(
            no_load_target.state_dict(), parent["model"], "disabled load_state_dict"
        )

        # 🔴 Resuming an already completed child only tested deserialization, not
        # continuation. Interrupt at two of FOUR registered updates, then actually
        # perform the remaining two under an unchanged launch_config.
        done, ck_r, _ = train(work, "RESUME", [
            "--fresh", *CHILD, *warm_flags, "--interrupt_after", "2",
        ], expected_code=75)
        interrupted = checkpoint(ck_r, "latest")
        assert interrupted["step"] == 2
        assert interrupted["warm_start"] == record
        resume_flags = ["--resume", str(ck_r / "ckpt_latest.pt")]

        done, _, _ = train(work, "RESUME", [
            *CHILD, *resume_flags,
        ], expected_code=None)
        refusal(done, "resume warm-start provenance mismatch")

        done, _, _ = train(work, "RESUME", [
            *CHILD, *resume_flags,
            "--warm_from", str(ck_c / "ckpt_final.pt"),
        ], expected_code=None)
        refusal(done, "DIFFERENT parent")

        # 🟢 Missing-parent recovery must reach restore_checkpoint. The previous
        # normalize_args existence check prevented this branch from ever running.
        absent = work / "new_host_without_parent.pt"
        done, _, _ = train(work, "RESUME", [
            *CHILD, *resume_flags, "--warm_from", str(absent),
        ], expected_code=None)
        refusal(done, "absent warm parent on resume requires")

        done, _, _ = train(work, "RESUME", [
            *CHILD, *resume_flags, "--warm_from", str(absent),
            "--warm_parent_sha256", wrong_pin,
        ], expected_code=None)
        refusal(done, "resume expected parent differs")

        done, _, _ = train(work, "RESUME", [
            *CHILD, *resume_flags, "--warm_from", str(absent),
            "--warm_parent_sha256", pin,
        ])
        resumed = checkpoint(ck_r)
        assert resumed["step"] == 4
        assert resumed["run_id"] == interrupted["run_id"]
        assert resumed["warm_start"] == interrupted["warm_start"]
        assert resumed["scientific_identity"] == interrupted["scientific_identity"]
        assert resumed["execution_segments"][-1]["start_completed_updates"] == 2
        for key in ("model", "opt", "sched", "gen", "torch_rng", "cuda_rng", "python_rng"):
            assert_tree_equal(resumed[key], child[key], key)
        # 🟡 CPU equality here does not certify compiled bf16 GPU continuation.

        # 🟢 Existing-parent resume is separately accepted; it preserves the whole
        # record, not merely one digest field.
        done, _, _ = train(work, "RESUME", [*CHILD, *warm_flags, *resume_flags])
        assert checkpoint(ck_r)["warm_start"] == record

        corrupt = copy.deepcopy(resumed)
        corrupt["warm_start"]["parent_run_id"] = "relabeled"
        torch.save(corrupt, ck_r / "ckpt_latest.pt")
        done, _, _ = train(work, "RESUME", [
            *CHILD, *warm_flags, *resume_flags,
        ], expected_code=None)
        refusal(done, "warm-start record integrity mismatch")

        # 🟢 A cold checkpoint cannot acquire a warm label simply by passing a path.
        done, _, _ = train(work, "COLD", [
            *CHILD, *warm_flags, "--resume", str(ck_c / "ckpt_latest.pt"),
        ], expected_code=None)
        refusal(done, "resume warm-start provenance mismatch")

        print("Warm-start controls completed successfully.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
