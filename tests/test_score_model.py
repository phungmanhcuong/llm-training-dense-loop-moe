"""score_model must rebuild a saved model so that it computes exactly what the trained model computed."""
import pytest
import torch

import score_model
import trainer_core as tc

SMALL = ["--fresh", "--layers", "2", "--d", "32", "--dff", "64", "--heads", "2", "--pos", "rope"]


def save(tmp_path, family, argv):
    args = tc.parser(family).parse_args(SMALL + argv)
    tc.normalize_args(args, family)
    torch.manual_seed(0)
    model = tc.Model(args, 122, 18).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save({"args": vars(args), "model": model.state_dict(), "step": 7}, path)
    return model, path


def same_output(trained, path):
    config, state = score_model.load(path)
    rebuilt, _ = score_model.build(config, 122, 18)
    rebuilt.load_state_dict(state, strict=True)
    rebuilt.eval()
    x = torch.randint(0, 120, (4, 18), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        return torch.equal(trained(x)[0], rebuilt(x)[0])


@pytest.mark.parametrize("argv", [["--loops", "2"],
                                  ["--loops", "2", "--loop_norm", "end"],
                                  ["--loops", "2", "--damp"]])
def test_looped_model_is_rebuilt_exactly(tmp_path, argv):
    # --loop_norm and --damp change the computation but no weight name, so a rebuild that
    # ignored them would load without error and score a different model.
    trained, path = save(tmp_path, "loop", argv)
    assert same_output(trained, path)


def test_moe_layer_placement_is_kept(tmp_path):
    trained, path = save(tmp_path, "moe", ["--experts", "4", "--topk", "2", "--moe_every", "2",
                                           "--moe_offset", "1", "--no-compile"])
    assert same_output(trained, path)
