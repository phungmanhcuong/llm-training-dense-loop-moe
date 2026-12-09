"""Warm-start provenance, launch validation, dataset loading and the S3 mirror, one rule at a time."""
import copy
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

import trainer_core as tc

from conftest import write_rows


@pytest.fixture(scope="module")
def parent(tiny_data, tmp_path_factory):
    """A finished tiny dense run, plus what a child of it would be launched with."""
    work = tmp_path_factory.mktemp("parent")
    argv = [
        "--fresh", "--data", str(tiny_data), "--batch", "8", "--layers", "2", "--d", "16",
        "--dff", "32", "--heads", "2", "--steps", "2", "--warmup", "2", "--every", "2",
        "--dev", "cpu", "--no-amp", "--no-fused", "--no-compile", "--pos", "rope",
    ]
    path = work / "ck" / "ckpt_final.pt"
    tc.run("loop", [*argv, "--ckpt_dir", str(path.parent), "--out", str(work / "out.json")])
    args = tc.normalize_args(tc.parser("loop").parse_args([*argv, "--loops", "2"]), "loop")
    return SimpleNamespace(
        path=path, work=work, args=args, launch=tc.effective_config(args),
        hashes=tc.load_data(tiny_data)[2], sources=tc.source_manifest("loop"),
    )


def warm(parent, path=None, **options):
    model = tc.Model(parent.args, 122, 18)
    record = tc.warm_start_from(
        path or parent.path, model, parent.launch, parent.hashes, parent.sources, **options)
    return record, model


def variant(parent, name, mutate):
    checkpoint = tc.load_checkpoint_snapshot(parent.path)[0]
    mutate(checkpoint)
    path = parent.work / f"{name}.pt"
    torch.save(checkpoint, path)
    return path


def first_weight(checkpoint):
    return checkpoint["model"]["emb.weight"]


PARENT_REFUSALS = {
    "older-schema": (lambda ck: ck.update(schema=2), "Pass --warm_legacy_schema"),
    "other-dataset": (lambda ck: ck["dataset_hashes"].update({"test.jsonl": "0" * 64}),
                      "trained on a different dataset"),
    "moe-parent": (lambda ck: ck["model"].update({"layers.1.moe.router.weight": torch.zeros(4, 16)}),
                   "parent is a sparse MoE model"),
    "no-launch": (lambda ck: ck.update(launch_config=None), "no launch configuration"),
    "incomplete": (lambda ck: ck.update(complete=False), "not a completed registered endpoint"),
    "stopped": (lambda ck: ck.update(stopped=True), "not a completed registered endpoint"),
    "controlled": (lambda ck: ck["hist"].append({"control_change": {}}),
                   "not a completed registered endpoint"),
    "no-sources": (lambda ck: ck.update(source_hashes=None), "no source manifest"),
    "no-run-id": (lambda ck: ck.update(run_id=""), "no run ID"),
    "missing-key": (lambda ck: ck["model"].pop("emb.weight"), "model key mismatch"),
    "non-tensor": (lambda ck: ck["model"].update({"emb.weight": 1.0}), "non-tensor model value"),
    "shape": (lambda ck: ck["model"].update({"emb.weight": torch.zeros(2, 2)}), "shape mismatch"),
    "dtype": (lambda ck: ck["model"].update({"emb.weight": first_weight(ck).double()}),
              "dtype mismatch"),
    "nonfinite": (lambda ck: first_weight(ck).fill_(float("nan")), "nonfinite model value"),
}


@pytest.mark.parametrize("name", sorted(PARENT_REFUSALS))
def test_warm_start_refuses_an_unusable_parent(parent, name):
    mutate, message = PARENT_REFUSALS[name]
    path = variant(parent, name, mutate)

    with pytest.raises(ValueError, match=message):
        warm(parent, path)


def test_warm_start_checks_the_pinned_digest_before_loading(parent):
    with pytest.raises(ValueError, match="does not match expected parent sha256"):
        warm(parent, expected_sha256="0" * 64)

    record, model = warm(parent, expected_sha256=tc.sha256_file(parent.path))

    saved = tc.load_checkpoint_snapshot(parent.path)[0]["model"]
    assert all(torch.equal(value, saved[name]) for name, value in model.state_dict().items())
    assert record["parent_completed_updates"] == 2
    assert record["changed_launch_keys"] == ["loops"]
    assert record["source_hashes_match"] is True


def test_declared_legacy_parent_is_accepted_and_recorded(parent):
    def to_schema_2(checkpoint):
        checkpoint.update(schema=2)
        del checkpoint["registered_endpoint_complete"], checkpoint["run_id"]

    path = variant(parent, "legacy", to_schema_2)

    record, _ = warm(parent, path, allow_legacy=True)

    assert record["legacy_schema_accepted"] is True and record["parent_schema"] == 2
    assert record["parent_run_id"] == f"derived-sha256-{tc.sha256_file(path)[:32]}"


def test_changed_parent_source_is_reported_not_refused(parent, capsys):
    def edit_sources(checkpoint):
        checkpoint["source_hashes"]["metrics.py"] = "0" * 64
        checkpoint["source_hashes"]["old_module.py"] = "1" * 64

    record, _ = warm(parent, variant(parent, "sources", edit_sources))

    assert record["source_hashes_match"] is False
    assert record["changed_common_source_files"] == ["metrics.py"]
    assert record["parent_only_source_files"] == ["old_module.py"]
    assert "WARNING: parent/child source manifests differ" in capsys.readouterr().out


RECORD_REFUSALS = [
    ({"record_schema": 99}, "invalid warm-start record schema"),
    ({"parent_sha256": "XYZ"}, "invalid warm-start parent digest"),
    ({"parent_run_id": ""}, "invalid warm-start parent run ID"),
    ({"parent_completed_updates": 0}, "invalid warm-start parent update count"),
    ({"parent_completed_updates": True}, "invalid warm-start parent update count"),
    ({"parent_launch_config": None}, "missing parent launch configuration"),
    ({"child_launch_config": {}}, "child launch mismatch"),
    ({"parent_dataset_hashes": {}}, "dataset record mismatch"),
    ({"child_source_hashes": {}}, "child source mismatch"),
    ({"changed_launch_keys": []}, "changed-key record mismatch"),
    ({"parent_registered_endpoint_complete": False}, "not registered complete"),
    ({"parent_completed_updates": 9}, "parent step/config mismatch"),
    ({"parent_source_hashes": None}, "missing parent source manifest"),
    ({"changed_common_source_files": ["metrics.py"]}, "source-difference record mismatch"),
    ({"parent_only_source_files": ["x.py"]}, "parent source-file record mismatch"),
    ({"child_only_source_files": ["x.py"]}, "child source-file record mismatch"),
    ({"source_hashes_match": False}, "source-match record mismatch"),
    ({"tensors_loaded": 0}, "invalid warm-start tensor count"),
]


def resealed(record, changes):
    edited = {key: value for key, value in record.items() if key != "record_sha256"}
    edited.update(copy.deepcopy(changes))
    edited["record_sha256"] = tc.json_sha256(edited)
    return edited


@pytest.mark.parametrize("changes, message", RECORD_REFUSALS, ids=[m for _, m in RECORD_REFUSALS])
def test_warm_record_with_a_false_claim_is_refused(parent, changes, message):
    record, _ = warm(parent)
    with pytest.raises(ValueError, match=message):
        tc.validate_warm_record(resealed(record, changes), parent.launch, parent.hashes, parent.sources)


def test_warm_record_edited_without_resealing_is_refused(parent):
    record, _ = warm(parent)
    with pytest.raises(ValueError, match="record integrity mismatch"):
        tc.validate_warm_record(dict(record, parent_run_id="relabeled"),
                                parent.launch, parent.hashes, parent.sources)
    with pytest.raises(ValueError, match="record schema"):
        tc.validate_warm_record(None, parent.launch, parent.hashes, parent.sources)


def test_legacy_record_may_lack_endpoint_flag_and_run_one_step_ahead(parent):
    record, _ = warm(parent)
    legacy = resealed(record, {"parent_registered_endpoint_complete": None,
                               "parent_completed_updates": 3})

    tc.validate_warm_record(legacy, parent.launch, parent.hashes, parent.sources, legacy=True)
    with pytest.raises(ValueError, match="not registered complete"):
        tc.validate_warm_record(legacy, parent.launch, parent.hashes, parent.sources)


BAD_LAUNCHES = [
    (["--layers", "0"], "layers must be positive"),
    (["--d", "30", "--heads", "4"], "head dimension must divide d"),
    (["--d", "12", "--heads", "4", "--pos", "rope"], "even for RoPE"),
    (["--init_depth", "-1"], "negative init_depth or limit"),
    (["--interrupt_after", "-1"], "negative benchmark or interruption"),
    (["--damp_compensate"], "--damp_compensate requires --damp"),
    (["--cot"], "--cot requires"),
    (["--lr", "1"], "invalid lr"),
    (["--wd", "-1"], "invalid wd or clip"),
    (["--bench", "5", "--bench_skip", "5"], "require 1 <= bench_skip < bench"),
    (["--bench_skip", "2"], "--bench_skip requires --bench"),
    (["--resume", "x.pt"], "exactly one of --fresh and --resume"),
    (["--warm_parent_sha256", "ABC"], "must be a lowercase SHA256"),
    (["--warm_parent_sha256", "0" * 64], "requires --warm_from"),
    (["--warm_from", "no-such-parent.pt"], "parent not found"),
    (["--legacy_resume"], "legacy migration is not implemented"),
]
BAD_MOE_LAUNCHES = [
    (["--experts", "0"], "invalid expert/block configuration"),
    (["--experts", "4", "--topk", "5"], "require 1 <= topk <= experts"),
    (["--experts", "4", "--layers", "1"], "contains no MoE blocks"),
    (["--experts", "4", "--dispatch", "sparse_eager"], "sparse_eager requires --no-compile"),
    (["--experts", "4", "--act_ckpt", "--no-compile"], "--act_ckpt supports dense blocks only"),
    (["--aux_alpha", "-1"], "aux_alpha must be finite and nonnegative"),
    (["--z_beta", "nan"], "z_beta must be finite and nonnegative"),
]


@pytest.mark.parametrize("family, argv, message", [
    *[("loop", argv, message) for argv, message in BAD_LAUNCHES],
    *[("moe", argv, message) for argv, message in BAD_MOE_LAUNCHES],
], ids=lambda value: " ".join(value) if isinstance(value, list) else None)
def test_invalid_launch_is_refused(family, argv, message):
    args = tc.parser(family).parse_args(["--fresh", *argv])
    with pytest.raises(ValueError, match=message):
        tc.normalize_args(args, family)


def test_damping_scales_the_residual_and_compensation_restores_the_function():
    def model(*extra):
        args = tc.parser("loop").parse_args(
            ["--fresh", "--layers", "2", "--d", "16", "--dff", "32", "--loops", "2", *extra])
        torch.manual_seed(3)
        return tc.Model(tc.normalize_args(args, "loop"), 122, 18).eval()

    plain, damped, compensated = model(), model("--damp"), model("--damp", "--damp_compensate")
    x = torch.randint(0, 120, (3, 18), generator=torch.Generator().manual_seed(1))

    assert damped.layers[0].damp == 0.5
    torch.testing.assert_close(compensated.layers[0].o.weight, 2 * plain.layers[0].o.weight)
    with torch.no_grad():
        torch.testing.assert_close(compensated(x)[0], plain(x)[0])
        assert not torch.allclose(damped(x)[0], plain(x)[0])


def edit_dataset(source, target, split, edit):
    shutil.copytree(source, target)
    path = target / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    write_rows(path, edit(rows))
    return target


def changed_first(**fields):
    return lambda rows: [dict(rows[0], **fields), *rows[1:]]


@pytest.mark.parametrize("split, edit, message", [
    ("train", changed_first(L=7), "train:0: invalid length"),
    ("train", changed_first(L=True), "train:0: invalid length"),
    ("test", changed_first(x=[120]), "test:0: invalid length"),
    ("train", lambda rows: [dict(rows[0], x=[120] * len(rows[0]["x"])), *rows[1:]],
     "train:0: invalid input"),
    ("train", changed_first(y=120), "train:0: invalid label"),
    ("train", lambda rows: [], "empty train"),
    ("test", lambda rows: [row for row in rows if row["L"] != 16], "missing a planned rung"),
])
def test_load_data_refuses_a_malformed_row(tiny_data, tmp_path, split, edit, message):
    broken = edit_dataset(tiny_data, tmp_path / "broken", split, edit)
    with pytest.raises(ValueError, match=message):
        tc.load_data(broken)


@pytest.mark.parametrize("field, value, message", [
    ("vocab", 100, "unexpected S5 ladder metadata"),
    ("max_L", 12, "unexpected maximum length"),
])
def test_load_data_refuses_unexpected_metadata(tiny_data, tmp_path, field, value, message):
    broken = tmp_path / "broken"
    shutil.copytree(tiny_data, broken)
    meta = json.loads((broken / "meta.json").read_text())
    (broken / "meta.json").write_text(json.dumps(dict(meta, **{field: value})))

    with pytest.raises(ValueError, match=message):
        tc.load_data(broken)


def test_load_data_refuses_missing_metadata_and_truncated_lines(tiny_data, tmp_path):
    with pytest.raises(FileNotFoundError):
        tc.load_data(tmp_path / "absent")
    broken = tmp_path / "broken"
    shutil.copytree(tiny_data, broken)
    with open(broken / "train.jsonl", "a") as stream:
        stream.write('{"L": 2, "x": [0,')
    with pytest.raises(json.JSONDecodeError):
        tc.load_data(broken)


def test_load_data_manifest_is_deterministic_and_limit_cuts_only_training(tiny_data):
    meta, data, hashes, manifest = tc.load_data(tiny_data)
    _, limited, hashes_again, manifest_again = tc.load_data(tiny_data, limit=5)

    assert manifest == manifest_again and hashes == hashes_again
    assert hashes["test.jsonl"] == tc.sha256_file(tiny_data / "test.jsonl")
    lengths = data["test"][2].tolist()
    assert [lengths[index] for index in manifest["row_indices"]] == sorted(lengths)
    body = {key: value for key, value in manifest.items() if key != "mapping_sha256"}
    assert manifest["mapping_sha256"] == tc.json_sha256(body)
    assert len(limited["train"][0]) == 5 and len(limited["test"][0]) == len(data["test"][0])
    X, _, L = data["train"]
    assert X.shape[1] == meta["max_L"] + 2
    assert all(int(X[i, L[i]]) == meta["EQ"] for i in range(len(X)))
    assert bool((X[0, int(L[0]) + 1:] == meta["PAD"]).all())


def remote_for(tmp_path, s3_uri="s3://bucket/cohort/"):
    return tc.Remote(SimpleNamespace(s3_uri=s3_uri, ckpt_dir=str(tmp_path / "ck"), s3_secs=1200))


def test_remote_uri_and_transfer_command(tmp_path, monkeypatch):
    remote = remote_for(tmp_path)
    assert remote.uri("/any/where/latest.json") == "s3://bucket/cohort/ck/latest.json"
    commands = []

    def fake_run(command, **options):
        commands.append(command)
        return SimpleNamespace(returncode=len(commands) - 1, stderr=" access denied \n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    remote.transfer("a.pt", "s3://bucket/a.pt")
    with pytest.raises(RuntimeError, match="S3 transfer failed: access denied"):
        remote.transfer("a.pt", "s3://bucket/a.pt")
    assert commands[0] == ["aws", "s3", "cp", "--only-show-errors", "a.pt", "s3://bucket/a.pt"]


def test_remote_pull_prefers_local_state_and_needs_a_uri(tmp_path, monkeypatch):
    remote = remote_for(tmp_path)
    monkeypatch.setattr(remote, "transfer", lambda source, destination: pytest.fail("no transfer"))
    local = tmp_path / "ckpt_latest.pt"
    local.write_bytes(b"local")
    remote.pull(local)
    assert local.read_bytes() == b"local"

    with pytest.raises(FileNotFoundError):
        remote_for(tmp_path, s3_uri="").pull(tmp_path / "absent.pt")


def test_remote_pull_of_a_named_object_and_of_a_bad_pointer(tmp_path, monkeypatch):
    remote = remote_for(tmp_path)
    objects = {remote.uri("ckpt_final.pt"): b"final",
               remote.uri("latest.json"): json.dumps({"checkpoint": "../evil.pt", "sha256": ""})}

    def download(source, destination):
        mode = "wb" if isinstance(objects[source], bytes) else "w"
        with open(destination, mode) as stream:
            stream.write(objects[source])

    monkeypatch.setattr(remote, "transfer", download)
    target = tmp_path / "new" / "ckpt_final.pt"
    remote.pull(target)
    assert target.read_bytes() == b"final"

    latest = tmp_path / "new" / "ckpt_latest.pt"
    with pytest.raises(ValueError, match="invalid remote checkpoint name"):
        remote.pull(latest)
    assert sorted(path.name for path in target.parent.iterdir()) == ["ckpt_final.pt"]


def test_remote_sync_is_throttled_and_survives_failures(tmp_path, monkeypatch, capsys):
    checkpoint, result = tmp_path / "ckpt_latest.pt", tmp_path / "out.json"
    checkpoint.write_bytes(b"weights")
    result.write_text("{}")
    sent = []
    idle = remote_for(tmp_path, s3_uri="")
    monkeypatch.setattr(idle, "transfer", lambda source, destination: sent.append(destination))
    idle.sync(checkpoint, result, force=True)
    assert sent == []

    remote = remote_for(tmp_path)
    monkeypatch.setattr(remote, "transfer", lambda source, destination: sent.append(destination))
    remote.sync(checkpoint, result)
    remote.sync(checkpoint, result)
    digest = tc.sha256_file(checkpoint)
    assert sent == [remote.uri(f"snapshot_{digest}.pt"), remote.uri("latest.json"),
                    remote.uri("out.json")]

    def offline(source, destination):
        raise RuntimeError("offline")

    failing = remote_for(tmp_path)
    monkeypatch.setattr(failing, "transfer", offline)
    failing.sync(checkpoint, result)
    assert failing.last_success is None
    assert "CHECKPOINT COMMIT FAILED: offline" in capsys.readouterr().out

    def result_fails(source, destination):
        if str(destination).endswith("out.json"):
            raise RuntimeError("offline")

    partial = remote_for(tmp_path)
    monkeypatch.setattr(partial, "transfer", result_fails)
    partial.sync(checkpoint, result, force=True)
    assert partial.last_success is not None
    assert "result mirror failed" in capsys.readouterr().out


def test_checkpoint_snapshot_hashes_the_bytes_it_loads(tmp_path):
    path = tmp_path / "ck.pt"
    torch.save({"model": {"_orig_mod.w": torch.ones(2)}}, path)
    digest = tc.sha256_file(path)

    value, returned = tc.load_checkpoint_snapshot(path, digest)

    assert returned == digest
    assert list(tc.plain_state(value["model"])) == ["w"]
    with pytest.raises(ValueError, match="expected parent sha256"):
        tc.load_checkpoint_snapshot(path, "0" * 64)
    torch.save([1, 2], path)
    with pytest.raises(ValueError, match="checkpoint must be an object"):
        tc.load_checkpoint_snapshot(path)


def test_plain_state_refuses_a_compiled_and_plain_copy_of_one_key():
    with pytest.raises(ValueError, match="duplicate normalized model key: w"):
        tc.plain_state({"w": 1, "_orig_mod.w": 2})


def test_small_provenance_helpers():
    assert tc.changed_keys({"a": 1, "b": None, "c": 3}, {"a": 1, "c": 4, "d": None}) == ["b", "c", "d"]
    assert tc.valid_sha256("a" * 64)
    assert not tc.valid_sha256("A" * 64) and not tc.valid_sha256("a" * 63) and not tc.valid_sha256(None)
    assert tc.json_sha256({"b": 1, "a": 2}) == tc.json_sha256({"a": 2, "b": 1})
    with pytest.raises(ValueError):
        tc.json_sha256({"a": float("nan")})
    assert tc.scientific_identity(None) == {"initialization": "cold"}


def test_source_manifest_lists_only_the_family_that_runs():
    loop, moe = tc.source_manifest("loop"), tc.source_manifest("moe")
    assert sorted(set(moe) - set(loop)) == ["moe_block.py", "train_moe.py"]
    assert sorted(set(loop) - set(moe)) == ["train_loop.py"]
    assert all(tc.valid_sha256(digest) for digest in moe.values())
    assert loop["metrics.py"] == moe["metrics.py"]


def test_execution_environment_on_cpu():
    environment = tc.execution_environment(torch.device("cpu"))
    assert environment["device_type"] == "cpu"
    assert environment["gpu"] is None and environment["driver_versions"] is None
    assert environment["torch"] == str(torch.__version__)
    assert "OMP_NUM_THREADS" in environment["environment"]
    json.dumps(environment, allow_nan=False)


def test_moe_optimizer_does_not_decay_1d_weights_or_routers(capsys):
    args = tc.parser("moe").parse_args(
        ["--fresh", "--layers", "2", "--d", "16", "--dff", "32", "--experts", "2", "--no-compile",
         "--no-fused", "--wd", "0.5"])
    model = tc.Model(tc.normalize_args(args, "moe"), 122, 18)

    optimizer, (decayed, undecayed) = tc.optimizer_for(model, args)

    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.5, 0.0]
    assert "layers.1.moe.router.weight" in undecayed
    assert "norm.weight" in undecayed and "layers.0.fc1.bias" in undecayed
    assert "layers.0.fc1.weight" in decayed and "emb.weight" in decayed
    assert sorted(decayed + undecayed) == sorted(name for name, _ in model.named_parameters())
    assert "NOT decayed" in capsys.readouterr().out


@pytest.mark.parametrize("records, step, expected", [
    ([], 100, []),
    ([{"max_share": .9, "effective_experts": 1.5, "prob_lift": .01}], 100,
     ["HIGH-SLOT-CONCENTRATION", "LOW-EFFECTIVE-EXPERT-COUNT", "LOW-PROBABILITY-LIFT"]),
    ([{"max_share": .9, "effective_experts": 1.5, "prob_lift": .01}], 10,
     ["HIGH-SLOT-CONCENTRATION", "LOW-EFFECTIVE-EXPERT-COUNT"]),
    ([{"max_share": .2, "effective_experts": 7.5, "prob_lift": .5}], 100, []),
])
def test_router_diagnostic_flags(records, step, expected):
    assert tc.diagnostic_flags(records, experts=8, topk=1, step=step, gate=50) == expected
