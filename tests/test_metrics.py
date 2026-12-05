import unittest

from metrics import contiguous_Lstar, final_Lstar, pack_bits, unpack_bits

LADDER = [2, 3, 4, 5, 6, 8, 10, 12, 16]


class MetricsTests(unittest.TestCase):
    def lstar(self, acc):
        return contiguous_Lstar(acc, levels=LADDER)

    def test_prefix(self):
        self.assertEqual(self.lstar({2: .99, 3: .99, 4: .80, 5: .99}), 3)
        self.assertEqual(self.lstar({2: .99, 4: .99}), 2)
        self.assertEqual(self.lstar({4: .99}), 0)
        self.assertEqual(self.lstar({}), 0)
        self.assertEqual(self.lstar({1: 1, 2: .94}), 0)
        self.assertEqual(self.lstar({1: 0, 2: .95, 3: .95}), 3)
        self.assertEqual(self.lstar({str(L): .99 for L in LADDER}), 16)
        self.assertEqual(self.lstar({**{L: .99 for L in LADDER}, 8: .94}), 6)

    def test_ladder_required(self):
        # 🔴 A regression test must reject the unsafe omitted-ladder API, not endorse it.
        with self.assertRaises(TypeError):
            contiguous_Lstar({2: .99, 4: .99})
        with self.assertRaises(ValueError):
            self.lstar({2: float("nan")})
        with self.assertRaises(ValueError):
            contiguous_Lstar({}, levels=[2, 2, 3])

    def test_final(self):
        evaluation = {"step": 1, "L_star": 3}
        control = {"step": 2, "control_change": {"stop": True}}
        self.assertEqual(final_Lstar([evaluation, control]), 3)
        self.assertIsNone(final_Lstar([control]))
        self.assertIsNone(final_Lstar([]))

    def test_bit_order_and_padding(self):
        self.assertEqual(pack_bits([True, False, True, False, True]), "a8")
        self.assertEqual(unpack_bits("a8", 5), [True, False, True, False, True])
        self.assertEqual(pack_bits([]), "")
        with self.assertRaises(ValueError):
            unpack_bits("af", 5)


if __name__ == "__main__":
    unittest.main()
