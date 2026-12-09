"""The modules split out of trainer_core: each one works alone and trainer_core still exports it."""
from types import SimpleNamespace

import pytest
import torch

import cli
import evaluation
import model as model_module
import provenance
import trainer_core as tc

MOVED = {
    cli: ("normalize_args", "parser"),
    evaluation: ("LADDER", "diagnostic_flags", "evaluate"),
    model_module: ("Block", "Model", "apply_rope", "rope_tables"),
    provenance: ("changed_keys", "json_sha256", "sha256_file", "source_manifest", "valid_sha256"),
}


def test_trainer_core_exports_the_same_objects_as_the_new_modules():
    for module, names in MOVED.items():
        for name in names:
            assert getattr(tc, name) is getattr(module, name), name
            assert name in tc.__all__


def test_every_exported_name_exists():
    assert all(hasattr(tc, name) for name in tc.__all__)


def test_source_manifest_hashes_every_module_the_trainer_imports():
    for family in ("loop", "moe"):
        manifest = provenance.source_manifest(family)
        assert {"trainer_core.py", "model.py", "cli.py", "evaluation.py", "provenance.py",
                "metrics.py", "live_control.py", "durable_io.py"} <= set(manifest)


def settings(family, *extra):
    argv = ["--fresh", "--layers", "2", "--d", "16", "--dff", "32", "--heads", "2", *extra]
    return cli.normalize_args(cli.parser(family).parse_args(argv), family)


def test_experts_sit_only_on_the_moe_positions():
    args = settings("moe", "--experts", "4", "--moe_every", "2")
    assert [model_module._experts_at(args, index) for index in range(2)] == [1, 4]
    network = model_module.Model(args, 122, 18)
    assert [block.moe is not None for block in network.layers] == [False, True]
    dense = settings("loop")
    assert [model_module._experts_at(dense, index) for index in range(2)] == [1, 1]


def test_first_fault_reported_is_the_earliest_check():
    # Two faults at once: the layer count is checked before the learning rate.
    with pytest.raises(ValueError, match="layers must be positive"):
        cli.normalize_args(
            cli.parser("loop").parse_args(["--fresh", "--layers", "0", "--lr", "5"]), "loop"
        )


def test_resume_without_the_parent_file_needs_its_digest(tmp_path):
    absent = str(tmp_path / "parent.pt")
    arguments = cli.parser("loop").parse_args(["--resume", "ckpt.pt", "--warm_from", absent])
    with pytest.raises(ValueError, match="absent warm parent on resume"):
        cli.normalize_args(arguments, "loop")
    arguments = cli.parser("loop").parse_args(
        ["--resume", "ckpt.pt", "--warm_from", absent, "--warm_parent_sha256", "a" * 64]
    )
    assert cli.normalize_args(arguments, "loop").stop_requested is False


def test_activation_recompute_gives_the_same_output_and_gradient():
    torch.manual_seed(0)
    layer = torch.nn.Linear(4, 4)
    wrapped = SimpleNamespace(calls=0)

    def block(h, cosine, sine):
        wrapped.calls += 1
        return layer(h)

    h = torch.randn(3, 4, requires_grad=True)
    plain = model_module._apply_block(block, h, None, None, False)
    recomputed = model_module._apply_block(block, h, None, None, True)
    assert torch.equal(plain, recomputed)
    grad_plain, = torch.autograd.grad(plain.sum(), h)
    grad_recomputed, = torch.autograd.grad(recomputed.sum(), h)
    assert torch.equal(grad_plain, grad_recomputed)
    assert wrapped.calls == 3  # one plain call, one checkpointed call, one recompute in backward


def test_router_counts_add_up_and_reject_a_changed_block_count():
    one = (torch.tensor([1.0, 3.0]), torch.tensor(2.5), 4)
    totals = evaluation._add_router_counts(None, (one,))
    totals = evaluation._add_router_counts(totals, (one,))
    assert totals[0][0].tolist() == [2.0, 6.0] and totals[0][1] == 5.0 and totals[0][2] == 8
    with pytest.raises(ValueError, match="router application count changed"):
        evaluation._add_router_counts(totals, (one, one))
    assert evaluation._router_records(None) == []
    record, = evaluation._router_records(totals)
    assert record["max_share"] == pytest.approx(0.75)
