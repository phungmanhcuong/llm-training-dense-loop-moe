"""The settings a run records must say what the run really did."""
import cli
import trainer_core as tc


def settings(family, argv):
    return cli.normalize_args(cli.parser(family).parse_args(["--fresh"] + argv), family)


def test_moe_runs_record_that_1d_weights_are_not_decayed():
    # Review round 1: MoE runs recorded decay_norms=True, but their optimizer never decays
    # 1-D weights or routers.
    args = settings("moe", ["--experts", "8"])
    assert args.decay_norms is False
    assert tc.effective_config(args)["decay_norms"] is False


def test_dense_and_looped_runs_still_decay_every_weight_by_default():
    assert settings("loop", []).decay_norms is True
    assert settings("loop", ["--no-decay_norms"]).decay_norms is False
