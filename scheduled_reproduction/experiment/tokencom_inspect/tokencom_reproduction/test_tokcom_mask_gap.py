"""Mask comparison invariants independent of the recorded image contents."""
import unittest
import numpy as np
from hashlib import sha256

import verify_tokcom_mask_gap as m


def sample():
    order = np.random.Generator(np.random.PCG64(m.first.PERMUTATIONS)).permutation(256)
    error = np.zeros((4,64),dtype=np.uint8)
    error[0,0] = error[1,0] = error[2,2] = 1
    flags = np.zeros_like(error)
    flags[:,1:3] = 1
    oracle = np.broadcast_to(error.any(axis=0),error.shape)
    def encode(data):
        source = np.zeros(256,dtype=np.uint8)
        source[order] = data.flatten()
        return np.packbits(source,bitorder="big").tobytes().hex()
    return dict(stem="im00_db6", trial=0, image_index=0, snr_db=6,
                perm_sha256=sha256(order.astype("<i8").tobytes()).hexdigest(),
                before_bits=encode(error), crc_bits=encode(flags), oracle_bits=encode(oracle),
                before=3, crc_missed=2, crc_masked=8, oracle_masked=8)


class PacketComparison(unittest.TestCase):
    def test_counts(self):
        d = m.compare(sample())
        self.assertEqual([d[k] for k in ("both","crc_only","truth_only","neither")],[1,1,1,61])
        self.assertEqual([d[k] for k in ("wrong_tokens","missed_tokens","crc_intact","truth_intact")],
                         [3,2,7,5])

    def test_damage_and_crc_are_distinct(self):
        row = sample()
        with self.assertRaises(ValueError):
            m.compare(dict(row,oracle_bits=row["crc_bits"]))

    def test_reject_inconsistent_counters(self):
        for k in ("before","crc_missed","crc_masked","oracle_masked"):
            row = sample()
            row[k] += 1
            with self.assertRaises(ValueError):
                m.compare(row)

    def test_reject_partial_packet(self):
        row = sample()
        with self.assertRaises(ValueError):
            m.compare(dict(row,crc_bits=row["before_bits"],crc_masked=3))

    def test_repeated_frames(self):
        with self.assertRaises(ValueError):
            m.summarize([m.compare(sample())]*400)

    def test_missing_coordinate(self):
        row=m.compare(sample())
        grid = [dict(row,trial=t,image_index=i,snr_db=s)
                for t in range(5) for s in (6,8) for i in range(40)]
        self.assertEqual(m.summarize(grid)["8"]["packets"],12800)
        with self.assertRaises(ValueError):
            m.summarize(grid[:-1])


if __name__ == "__main__":
    unittest.main()
