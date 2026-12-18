"""Pure-Python negative controls for stage 87, independent of private arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import verify_stage87_design as v


def frame():
    # Errors in two packets. One packet with two wrong IDs escaped CRC.
    return dict(before_bits=f"{0x301:064x}", crc_bits=f"{0xff:064x}", oracle_bits=f"{0xf0f:064x}",
                before=3, crc_missed=2, crc_masked=8, oracle_masked=8, stem="im00_db6_t2",
                trial=2, snr_db=6, image_index=0, image_sha256="a"*64, phy_sha256="c"*64)


def case():
    item = frame()
    key = item["stem"] + "_seed20261124_c1"
    gen = dict(key=key, seed=v.SEEDS[0], class_mode=1, provided_label=0, imagenet_id=0,
               path="receiver_crc_with_cmi", stem=item["stem"], trial=2, snr_db=6, image_index=0,
               image_sha256=item["image_sha256"], phy_sha256=item["phy_sha256"],
               ids_sha256="d"*64, masked=8, before=3, after=4, steps=4, unmasked_errors=2,
               repaired=1, spoiled=2)
    score = dict(key=key, source_sha256=item["image_sha256"], role="generated",
                 lock_sha256="e"*64, ids_sha256="d"*64, errors=4)
    return item, gen, score, v.SEEDS[0], "e"*64, v.masks(item)


def triplet():
    return [dict(v.masks(frame()), trial=2, image_index=0, snr_db=6, seed=seed,
                 phy_sha256="c"*64, crc_steps_observed=4) for seed in v.SEEDS]


class ScheduleTest(unittest.TestCase):
    def test_known_boundaries(self):
        self.assertEqual([v.steps(x) for x in (0, 1, 4, 8, 32, 160, 168, 256)], [0, 1, 3, 4, 9, 24, 25, 32])
        self.assertEqual(sorted(set(v.steps(x) for x in range(257))), list(range(33)))

    def test_invalid_sizes(self):
        for x in (-1, 257, True, 4.0):
            with self.subTest(x=x), self.assertRaises(ValueError):
                v.steps(x)


class MaskTest(unittest.TestCase):
    def test_crc_miss_is_added(self):
        result = v.masks(frame())
        self.assertEqual((result["added"], result["removed"]), (4, 4))
        self.assertEqual((result["crc_selected_intact"], result["oracle_selected_intact"]), (7, 5))
        self.assertEqual(result["oracle_tokens"] - result["before"], 5)

    def test_uncovered_error(self):
        with self.assertRaisesRegex(ValueError, "wrong offline mask"):
            v.masks(dict(frame(), oracle_bits=f"{0xf00f:064x}"))

    def test_partial_packet_or_malformed_bitmap(self):
        with self.assertRaisesRegex(ValueError, "wrong packet size"):
            v.masks(dict(frame(), crc_bits=f"{0x7f:064x}", crc_masked=7))
        with self.assertRaisesRegex(ValueError, "bitmap"):
            v.masks(dict(frame(), crc_bits="ff"))

    def test_miss_count_is_not_packet_count(self):
        with self.assertRaisesRegex(ValueError, "mask counts"):
            v.masks(dict(frame(), crc_missed=1))


class PairTest(unittest.TestCase):
    def test_case_includes_matching_seed_and_hash(self):
        control = v.check_case(*case())
        self.assertEqual(control["seed"], v.SEEDS[0])
        self.assertEqual(control["crc_ids_sha256"], "d"*64)

    def test_wrong_label_seed_frame_or_score(self):
        for i, k, wrong in ((1, "provided_label", 217), (1, "seed", v.SEEDS[1]), (1, "trial", 1),
                            (2, "ids_sha256", "0"*64), (2, "errors", 5), (2, "role", "unanimous")):
            args = case()
            args[i][k] = wrong
            with self.subTest(k=k), self.assertRaises(ValueError):
                v.check_case(*args)

    def test_different_step_count_and_impossible_repair(self):
        for k, wrong in (("steps", 5), ("repaired", 2), ("unmasked_errors", 0), ("spoiled", 0)):
            args = case()
            args[1][k] = wrong
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "CRC receipt"):
                v.check_case(*args)

    def test_physical_counts_once_steps_thrice(self):
        summary = v.summarize(triplet())
        self.assertEqual((summary["frames"], summary["pairs"], summary["equal"]), (1, 3, 1))
        self.assertEqual((summary["crc_tokens"], summary["oracle_tokens"]), (8, 8))
        self.assertEqual((summary["crc_steps"], summary["projected_steps"]), (12, 12))
        self.assertEqual((summary["before"], summary["crc_missed"]), (3, 2))

    def test_duplicate_missing_or_misaligned_seed(self):
        group = triplet()
        for invalid in (group[:2], group + group[:1], group[:2] + [dict(group[2], phy_sha256="0"*64)],
                        group[:2] + [dict(group[2], seed=1)]):
            with self.assertRaises(ValueError):
                v.summarize(invalid)

    def test_existing_index_cannot_be_overwritten(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            v.ensure(path, b"frozen")
            v.ensure(path, b"frozen")
            with self.assertRaisesRegex(ValueError, "differs"):
                v.ensure(path, b"changed")
            self.assertEqual(path.read_bytes(), b"frozen")


if __name__ == "__main__":
    unittest.main()
