import unittest
import torch
from state_contract import compare_state, padding_variant, stream_mask


class Contract(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(3, 2, 32, dtype=torch.bfloat16)
        self.ranges = [(0, 3), (3, 3), (6, 7), (13, 7)]

    def test_padding_and_full_transfer(self):
        for arm in ["original", "zero", "pattern"]:
            p = padding_variant(self.x, self.ranges, arm)
            s = compare_state(self.x, p, p.clone(), self.ranges)
            self.assertEqual(s, dict(ref_p_effective=0, ref_p_padding=72 if arm == "pattern" else 0,
                                     p_d_full=0))
        self.assertEqual(compare_state(self.x, p, self.x, self.ranges)["p_d_full"], 72)
        self.assertEqual(int(self.x.count_nonzero()), 0)

    def test_every_stream_and_attention(self):
        for offset, width in self.ranges:
            p = self.x.clone()
            p[0, 0, offset + width - 1] = -0.0
            self.assertEqual(compare_state(self.x, p, p, self.ranges)["ref_p_effective"], 1)
        p = self.x.clone()
        p[..., -1] = 2
        self.assertEqual(compare_state(self.x, p, p)["ref_p_effective"], 6)

    def test_metadata(self):
        for bad in (self.ranges[:3], [*self.ranges[:3], (0, 5)], [*self.ranges[:3], (30, 4)]):
            with self.assertRaises(ValueError):
                stream_mask(32, bad, "cpu")
        with self.assertRaises(ValueError):
            compare_state(self.x, self.x.float(), self.x, self.ranges)
        with self.assertRaises(ValueError):
            compare_state(self.x, self.x, self.x[:1], self.ranges)


if __name__ == "__main__":
    unittest.main()
