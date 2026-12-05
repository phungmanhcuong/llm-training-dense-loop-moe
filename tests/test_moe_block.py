import copy
import unittest

import torch
from torch.nn import functional as F

from moe_block import MoEFFN, aux_bounds, sink_reference


class MoETests(unittest.TestCase):
    def test_bounds_are_bounds_not_constructions(self):
        self.assertEqual(aux_bounds(8, 8), (1, 1))
        self.assertEqual(aux_bounds(1, 1), (1, 1))
        self.assertEqual(aux_bounds(8, 2), (0, 4))
        self.assertAlmostEqual(sink_reference(8, 2), 8 / 14)
        probability = torch.tensor([[.51, .49]] * 3 + [[.01, .99]], dtype=torch.double)
        module = MoEFFN(4, 8, 2, 1).double()
        with torch.no_grad():
            module.router.weight.copy_(probability.log().T)
        module(torch.eye(4, dtype=torch.double)[None])
        self.assertAlmostEqual(float(module.last["aux"]), .885)
        self.assertLess(float(module.last["aux"]), sink_reference(2, 1))

    def test_full_topk_underflow(self):
        module = MoEFFN(2, 4, 4, 4)
        with torch.no_grad():
            module.router.weight.zero_()
            module.router.weight[:, 0] = torch.tensor([1000., -1000., -1000., -1000.])
        module(torch.tensor([[[1., 0.], [1., 0.]]]))
        self.assertTrue(torch.equal(module.last["counts"], torch.full((4,), 2.)))
        self.assertAlmostEqual(float(module.last["aux"]), 1.0)

    def test_precision_is_production_precision(self):
        module = MoEFFN(8, 16, 4, 2)
        x = torch.randn(2, 7, 8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            module(x)
            self.assertEqual(module.last["logits_dtype"], torch.float32)
            self.assertEqual(
                F.linear(x.reshape(-1, 8), module.router.weight).dtype, torch.bfloat16
            )
        module.double()(x.double())
        self.assertEqual(module.last["logits_dtype"], torch.float64)

    def test_static_sparse_forward_and_gradient_parity(self):
        # 🟡 This checks mathematical parity on finite, ordinary routing. Idle experts
        #    may have grad=None in sparse mode but zero tensors in static mode; an AdamW
        #    update can distinguish those, so this is not optimizer-trajectory equivalence.
        torch.manual_seed(123)
        static = MoEFFN(8, 16, 4, 2).double()
        sparse = copy.deepcopy(static)
        sparse.dispatch = "sparse_eager"
        x = torch.randn(3, 5, 8, dtype=torch.double, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        a, b = static(x), sparse(y)
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
        (a.square().sum() + static.last["aux"] + .01 * static.last["z"]).backward()
        (b.square().sum() + sparse.last["aux"] + .01 * sparse.last["z"]).backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-9, atol=1e-9)
        for pa, pb in zip(static.parameters(), sparse.parameters()):
            ga = pa.grad if pa.grad is not None else torch.zeros_like(pa)
            gb = pb.grad if pb.grad is not None else torch.zeros_like(pb)
            torch.testing.assert_close(ga, gb, rtol=1e-9, atol=1e-9)

    def test_upper_bound_and_assignment_mass(self):
        for E, k in ((8, 2), (8, 8), (4, 1), (16, 2)):
            module = MoEFFN(8, 16, E, k)
            module(torch.randn(2, 10, 8))
            lo, hi = aux_bounds(E, k)
            self.assertGreaterEqual(float(module.last["aux"]), lo - 1e-6)
            self.assertLessEqual(float(module.last["aux"]), hi + 1e-6)
            self.assertEqual(float(module.last["counts"].sum()), 20 * k)


if __name__ == "__main__":
    unittest.main()
