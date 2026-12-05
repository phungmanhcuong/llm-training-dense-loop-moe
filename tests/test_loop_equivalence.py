# 🔴 The old all-entries o.weight perturbation lies in a LayerNorm gauge direction:
# it adds a common-channel residual shift, invisible to subsequent pre-LayerNorm
# branches and removed by final LayerNorm. A tiny output change does not imply that
# the perturbation failed to land.
#
# 🟡 These proposed CPU/fp64 tests have not been executed in this review. They test
# dense production blocks, not CUDA capture, trained-parent stability or training quality.

import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from trainer_core import Model


def config(*, layers=2, loops=3, pos="rope", loop_norm="end", init_depth=0):
    return SimpleNamespace(
        layers=layers, loops=loops, d=16, heads=2, dff=32,
        pos=pos, loop_norm=loop_norm, init_depth=init_depth,
        experts=1, topk=2, moe_every=2, moe_offset=0, dispatch="static",
        damp=False, damp_compensate=False,
    )


class ExplicitTiledStack(nn.Module):
    # 🟢 The reference traverses a flat untied stack, independently implementing
    # composition while copying the production blocks' local computations.
    def __init__(self, tied):
        super().__init__()
        if tied.loop_norm != "end":
            raise ValueError("the ordinary tiled-stack reference requires loop_norm=end")
        self.pos_type = tied.pos_type
        self.emb = copy.deepcopy(tied.emb)
        if self.pos_type == "learned":
            self.pos = copy.deepcopy(tied.pos)
        else:
            self.register_buffer("rope_cos", tied.rope_cos.detach().clone())
            self.register_buffer("rope_sin", tied.rope_sin.detach().clone())
        self.layers = nn.ModuleList([
            copy.deepcopy(block)
            for _ in range(tied.K)
            for block in tied.layers
        ])
        self.norm = copy.deepcopy(tied.norm)
        self.head = copy.deepcopy(tied.head)

    def forward(self, tokens):
        hidden = self.emb(tokens)
        if self.pos_type == "learned":
            hidden = hidden + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
            cosine = sine = None
        else:
            cosine, sine = self.rope_cos, self.rope_sin
        for block in self.layers:
            hidden = block(hidden, cosine, sine)
        return self.head(self.norm(hidden))


def objective(logits, targets, probe):
    return (
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        + 0.1 * (logits * probe).mean()
    )


class LoopEquivalenceTests(unittest.TestCase):
    def make_pair(self, *, layers=2, loops=3, pos="rope"):
        torch.manual_seed(1729)
        tied = Model(config(layers=layers, loops=loops, pos=pos), 122, 18).double()
        tiled = ExplicitTiledStack(tied)
        rng = torch.Generator().manual_seed(2718)
        tokens = torch.randint(122, (3, 7), generator=rng)
        targets = torch.randint(122, (3, 7), generator=rng)
        probe = torch.randn(3, 7, 122, generator=rng, dtype=torch.float64)
        return tied, tiled, tokens, targets, probe

    def assert_close(self, actual, expected):
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertTrue(torch.isfinite(expected).all().item())
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=2e-12)

    def check_pair(self, *, layers, loops, pos):
        tied, tiled, tokens, targets, probe = self.make_pair(
            layers=layers, loops=loops, pos=pos
        )
        self.assertEqual(len(tied.layers), layers)
        self.assertEqual(len(tiled.layers), layers * loops)

        tied_parameters = list(tied.parameters())
        # 🔴 parameters() removes duplicate objects by default. To make this aliasing
        # control meaningful, inspect every registration before checking uniqueness.
        tiled_registrations = list(tiled.named_parameters(remove_duplicate=False))
        tiled_parameters = [parameter for _, parameter in tiled_registrations]
        self.assertEqual(len({id(p) for p in tiled_parameters}), len(tiled_parameters))
        self.assertEqual(
            len({p.data_ptr() for p in tiled_parameters}), len(tiled_parameters)
        )
        self.assertFalse(
            {p.data_ptr() for p in tied_parameters}
            & {p.data_ptr() for p in tiled_parameters}
        )
        block_count = sum(p.numel() for p in tied.layers.parameters())
        self.assertEqual(
            sum(p.numel() for p in tiled_parameters)
            - sum(p.numel() for p in tied_parameters),
            (loops - 1) * block_count,
        )

        for index, block in enumerate(tiled.layers):
            for name, value in block.state_dict().items():
                self.assertTrue(torch.equal(
                    value, tied.layers[index % layers].state_dict()[name]
                ))

        inputs = {}

        def retain_input(key):
            def hook(module, arguments, output):
                # 🟢 Integer IDs have no derivative; compare embedding-output gradients.
                output.retain_grad()
                inputs[key] = output
            return hook

        hooks = [
            tied.emb.register_forward_hook(retain_input("tied")),
            tiled.emb.register_forward_hook(retain_input("tiled")),
        ]
        try:
            y_tied, aux, z, diagnostics = tied(tokens)
            y_tiled = tiled(tokens)
            self.assert_close(y_tied, y_tiled)
            self.assertEqual(aux.item(), 0.0)
            self.assertEqual(z.item(), 0.0)
            self.assertEqual(diagnostics, ())
            objective(y_tied, targets, probe).backward()
            objective(y_tiled, targets, probe).backward()
        finally:
            for hook in hooks:
                hook.remove()

        self.assertIsNotNone(inputs["tied"].grad)
        self.assertIsNotNone(inputs["tiled"].grad)
        self.assertGreater(inputs["tied"].grad.abs().max().item(), 1e-12)
        self.assert_close(inputs["tied"].grad, inputs["tiled"].grad)

        for index, block in enumerate(tied.layers):
            for name, parameter in block.named_parameters():
                self.assertIsNotNone(parameter.grad, (index, name))
                copies = [
                    dict(tiled.layers[index + repeat * layers].named_parameters())[name]
                    for repeat in range(loops)
                ]
                for parameter_copy in copies:
                    self.assertIsNotNone(parameter_copy.grad, (index, name))
                gradient_sum = torch.stack([p.grad for p in copies]).sum(0)
                self.assert_close(parameter.grad, gradient_sum)

        tiled_names = dict(tiled.named_parameters())
        for name, parameter in tied.named_parameters():
            if name.startswith("layers."):
                continue
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(tiled_names[name].grad, name)
            self.assert_close(parameter.grad, tiled_names[name].grad)

    def test_forward_input_and_parameter_gradients(self):
        for layers, loops, pos in (
            (2, 1, "rope"), (2, 3, "rope"), (2, 3, "learned"), (8, 2, "rope"),
            # 🟡 Small-width 32-block composition exercises the warm cohort's L/K,
            # not its full-width GPU performance or numerical conditioning.
            (32, 2, "rope"),
        ):
            with self.subTest(layers=layers, loops=loops, pos=pos):
                self.check_pair(layers=layers, loops=loops, pos=pos)

    def test_nongauge_perturbation_breaks_forward_and_matches_derivative(self):
        tied, tiled, tokens, targets, probe = self.make_pair()
        baseline = tiled(tokens).detach()
        objective(tiled(tokens), targets, probe).backward()
        parameter = tiled.layers[len(tied.layers)].o.weight
        gradient = parameter.grad.detach()
        flat_index = int(gradient.abs().argmax())
        row, column = divmod(flat_index, parameter.shape[1])
        derivative = gradient[row, column].item()
        self.assertGreater(abs(derivative), 1e-10)
        original = parameter.detach().clone()
        tied_original = tied.layers[0].o.weight.detach().clone()

        def value_at(delta):
            with torch.no_grad():
                parameter.copy_(original)
                parameter[row, column].add_(delta)
                return objective(tiled(tokens), targets, probe).item()

        epsilon = 1e-5
        plus = value_at(epsilon)
        minus = value_at(-epsilon)
        numerical = (plus - minus) / (2 * epsilon)
        self.assertAlmostEqual(
            numerical, derivative, delta=max(2e-8, abs(derivative) * 2e-4)
        )

        with torch.no_grad():
            parameter.copy_(original)
            parameter[row, column].add_(1e-3)
            changed = tiled(tokens)
        self.assertEqual(torch.count_nonzero(parameter.detach() - original).item(), 1)
        self.assertTrue(torch.equal(tied.layers[0].o.weight, tied_original))
        self.assertGreater((changed - baseline).abs().max().item(), 1e-8)
        self.assertFalse(torch.allclose(changed, baseline, rtol=0, atol=1e-10))

    def test_old_control_is_a_layernorm_gauge_direction(self):
        _, tiled, tokens, _, _ = self.make_pair()
        with torch.no_grad():
            baseline = tiled(tokens)
            parameter = tiled.layers[2].o.weight
            original = parameter.clone()
            parameter.add_(1e-3)
            changed = tiled(tokens)
        self.assertGreater((parameter - original).abs().min().item(), 0.000999)
        self.assert_close(changed, baseline)

    def test_missing_pass_is_detected(self):
        tied, tiled, tokens, _, _ = self.make_pair()
        baseline = tiled(tokens).detach()
        tied.K -= 1
        changed = tied(tokens)[0].detach()
        self.assertGreater((changed - baseline).abs().max().item(), 1e-8)

    def test_detached_recurrence_is_detected_by_input_gradient(self):
        tied, tiled, tokens, targets, probe = self.make_pair()
        saved = {}

        def retain(module, arguments, output):
            output.retain_grad()
            saved["input"] = output

        calls = 0

        def detach_first_pass(module, arguments, output):
            nonlocal calls
            calls += 1
            return output.detach() if calls == 1 else output

        input_hook = tied.emb.register_forward_hook(retain)
        detach_hook = tied.layers[-1].register_forward_hook(detach_first_pass)
        try:
            actual = tied(tokens)[0]
            self.assert_close(actual, tiled(tokens))
            objective(actual, targets, probe).backward()
            self.assertIsNone(saved["input"].grad)
        finally:
            input_hook.remove()
            detach_hook.remove()

    def test_inside_norm_is_not_ordinary_tiling(self):
        tied, tiled, tokens, _, _ = self.make_pair()
        tied.loop_norm = "inside"
        self.assertGreater(
            (tied(tokens)[0] - tiled(tokens)).abs().max().item(), 1e-8
        )


if __name__ == "__main__":
    unittest.main()
