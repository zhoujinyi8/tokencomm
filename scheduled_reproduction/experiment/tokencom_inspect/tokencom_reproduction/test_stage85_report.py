"""Deterministic, in-memory checks for the paired stage 85 direct-reception report."""
import csv
import io
from itertools import product
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import report_stage85 as report

STRIDE = 100_001_000
SAMPLE = np.tile(np.arange(40), (3, 1))


def bitmap(indices):
    mask = np.zeros(256, dtype=np.uint8)
    mask[indices] = 1
    return np.packbits(mask, bitorder="big").tobytes().hex()


def example():
    order = np.random.default_rng(report.radio84.PERMUTATIONS + 32).permutation(256)
    packets = order.reshape(4, 64).T
    # Packet 3 has one error. Packet 34 has two undetected errors. Packet 7 is intact.
    errors = [packets[3, 0], packets[34, 1], packets[34, 2]]
    row = dict(image_index=32, before_bits=bitmap(errors), crc_bits=bitmap(packets[[3, 7]]),
               oracle_bits=bitmap(packets[[3, 34]]), before=3, crc_masked=8, oracle_masked=8,
               crc_missed=2, symbols=1664, perm_sha256=report.ctrl.sha(order.astype("<i8").tobytes()))
    return row, sorted(map(int, errors[1:]))


def sample_rows():
    clear = "0"*64
    counts = report.packet_counts(dict(before_bits=clear, crc_bits=clear, oracle_bits=clear, before=0,
                                       crc_masked=0, oracle_masked=0, crc_missed=0, symbols=1664))
    for i, s, t in product(range(40), report.SNRS, report.TRIALS):
        stem = f"im{i:02d}_db{s}" + (f"_t{t}" if t else "")
        item = dict(stem=stem, source_stage=85 if t else 84, image_index=i, snr_db=s, trial=t,
                    rx_sha256=f"id{i}", phy_sha256=stem, **counts,
                    missed_packet_indices=[], missed_token_indices=[],
                    residual_ter=0., psnr_raw=float(i+s+t), lpips_normalized=(10-s)/10,
                    clip_clipped=s/16.)
        if (i,s,t) == (32,6,2):
            raw, _ = example()
            item.update(**report.packet_counts(raw), **report.missed_locations(raw),
                        residual_ter=3/256, rx_sha256="damaged")
        yield item


class PacketTests(unittest.TestCase):
    def test_packet_partition_and_original_coordinates(self):
        raw, positions = example()
        counts = report.packet_counts(raw)
        self.assertEqual([counts[k] for k in report.PARTITION], [1,1,1,61])
        self.assertEqual(counts["crc_intact_positions"], 7)
        self.assertEqual(report.missed_locations(raw),
                         {"missed_packet_indices":[34], "missed_token_indices":positions})

    def test_wrong_bitmap_count_or_budget(self):
        raw, _ = example()
        for change in [dict(crc_missed=1), dict(symbols=1663), dict(before=True), dict(oracle_bits="0"*64),
                       dict(crc_bits="1"*63)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.packet_counts({**raw, **change})

    def test_packet_order_and_whole_packet_flag(self):
        raw, _ = example()
        broken = int(raw["crc_bits"], 16)
        broken ^= (broken & -broken) | ((~broken) & -(~broken))
        self.assertEqual(broken.bit_count(), 8)
        for change in [dict(crc_bits=f"{broken:064x}"), dict(image_index=33)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.missed_locations({**raw, **change})

    def test_required_sionna_match(self):
        good = dict(stage=85, sionna_receipt_verified=True, source_phy_sha256="f"*64, frames=320,
                    per_packet_seeds=20480, symbols=532480)
        report.check_replay(good, 85, "f"*64, 320)
        for change in [dict(stage=84), dict(frames=80), dict(sionna_receipt_verified=False),
                       dict(source_phy_sha256="e"*64), dict(per_packet_seeds=64), dict(symbols=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.check_replay({**good, **change}, 85, "f"*64, 320)

    def test_seed_stride_collision_with_shuffle(self):
        protocol = dict(noise_base=84_000_000_000, perm_base=84_100_000_000, noise_trial_stride=STRIDE)
        first = report.noise_seeds(protocol)
        self.assertEqual(len(first), 400)
        self.assertEqual(first[32,6,2], 84_000_000_001+32_000_000+STRIDE*2)
        self.assertEqual(first[0,8,0]-first[0,6,0], 40000)
        with self.assertRaisesRegex(ValueError, "collision"):
            report.noise_seeds({**protocol, "noise_trial_stride":100_000_000})


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(sample_rows())
        cls.vq = np.zeros((40,4))
        with patch.object(report.ctrl, "draws", return_value=SAMPLE):
            cls.summary = report.summarize(cls.rows, cls.vq, {}, STRIDE)

    def test_missing_repeated_or_wrong_origin(self):
        for rows in (self.rows[:-1], self.rows+[self.rows[0]],
                     [{**self.rows[0], "trial":False}]+self.rows[1:],
                     [{**self.rows[0], "source_stage":85}]+self.rows[1:]):
            with self.assertRaises(ValueError):
                report.index(rows)

    def test_unique_vectors_and_budget_counted_separately(self):
        v = self.summary["totals"]
        self.assertEqual(v["frames"], 400)
        self.assertEqual(v["distinct_rx_vectors"], 41)
        self.assertEqual(v["distinct_rx_per_image_snr"], {"1":79,"2":1,"3":0,"4":0,"5":0})
        self.assertEqual(v["distinct_phy_archives"], 400)
        self.assertEqual(v["symbols"], 665600)
        self.assertEqual(v["packets"], 25600)
        self.assertEqual(v["wire_bits"], 2662400)
        self.assertEqual(v["exact_frames"], 399)
        self.assertEqual(self.summary["new_generations"], 0)

    def test_mean_noise_and_class_pairing(self):
        a = self.summary["by_snr"]["6"]
        self.assertEqual(a["direct_estimates"]["psnr_raw"]["by_class"], list(range(23,33)))
        self.assertEqual(a["direct"]["psnr_raw"], 27.5)
        self.assertEqual(a["later_minus_trial0"]["psnr_raw"]["mean"], 2.5)
        self.assertEqual(a["direct"]["residual_ter"], 3/51200)
        sd = a["within_image"]["psnr_raw"]
        self.assertAlmostEqual(sd["mean_sd"], math.sqrt(2.5))
        self.assertEqual(sd["mean_range"], 4.)
        d = self.summary["eight_minus_six"]
        self.assertEqual(d["psnr_raw"]["ci95"], [2.,2.])
        self.assertEqual(d["lpips_normalized"]["improved_images"], 40)
        self.assertEqual(d["residual_ter"]["improved_images"], 1)
        self.assertEqual(d["residual_ter"]["by_image"][32], -3/(5*256))

    def test_nonfinite_incomplete_or_wrong_vq(self):
        with self.assertRaises(ValueError):
            report.variability(np.ones((40,4,4)))
        with self.assertRaises(ValueError):
            report.variability(np.full((40,5,4), np.nan))
        with self.assertRaises(ValueError):
            report.aggregate(np.zeros((40,5,4)), np.ones((40,4)), SAMPLE)

    def test_csv_matches_report_and_missed_locations(self):
        raw = report.csv_bytes(self.rows[::-1])
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual([r["stem"] for r in rows], [r["stem"] for r in self.rows])
        missed = [r for r in rows if int(r["crc_missed"])]
        self.assertEqual(len(missed), 1)
        self.assertEqual(missed[0]["stem"], "im32_db6_t2")
        self.assertEqual(json.loads(missed[0]["missed_packet_indices"]), [34])
        self.assertEqual(json.loads(missed[0]["missed_token_indices"]), example()[1])
        self.assertEqual(self.summary["missed_frames"][0]["missed_token_indices"], example()[1])
        doc = report.render(self.summary)
        self.assertIn("im32_db6_t2", doc)
        self.assertIn("包号 34", doc)
        self.assertIn(report.TABLE, doc)

    def test_summary_rebuild_is_read_only_and_rejects_changes(self):
        data = (self.rows, self.vq, {}, STRIDE)
        with patch.object(report, "collect", return_value=data), \
                patch.object(report.ctrl, "draws", return_value=SAMPLE), \
                patch.object(report.ctrl, "write_once") as write, \
                patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "summary"):
                report.verify(Path("no-data-needed"))
            write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
