"""The three-seed switch must have no access to the transmitted reference."""
import unittest
import numpy as np
from score_stage81_unanimous import select


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.rx = np.zeros(256, dtype="<i4")
        self.mask = np.zeros(256, dtype=bool)
        self.mask[:5] = True
        self.candidates = np.array([self.rx.copy() for _ in range(3)])
        self.candidates[:, :5] = [[7, 1, 2, 3, 0], [7, 1, 4, 5, 0], [7, 9, 2, 5, 0]]

    def test_unanimous_only(self):
        y, n = select(self.rx, self.mask, self.candidates)
        self.assertEqual(n, 2)
        self.assertEqual(y.tolist(), [7]+[0]*255)
        self.assertTrue((self.rx==0).all())

    def test_unmasked_tampering(self):
        self.candidates[1, 255] = 3
        with self.assertRaisesRegex(ValueError, "unmasked"):
            select(self.rx, self.mask, self.candidates)

    def test_consensus_requires_all_three(self):
        with self.assertRaisesRegex(ValueError, "seed or mask"):
            select(self.rx, self.mask, self.candidates[:2])

    def test_bad_token_id(self):
        self.candidates[0, 0] = 1024
        with self.assertRaisesRegex(ValueError, "invalid IDs"):
            select(self.rx, self.mask, self.candidates)

    def test_two_equivalent_orders(self):
        out, accepted = select(self.rx, self.mask, self.candidates)
        reverse, count = select(self.rx, self.mask, self.candidates[::-1])
        self.assertEqual(count, accepted)
        np.testing.assert_array_equal(out, reverse)


if __name__ == "__main__":
    unittest.main()
