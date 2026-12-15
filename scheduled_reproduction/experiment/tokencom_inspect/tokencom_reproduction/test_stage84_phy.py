"""Lightweight packet and receipt integrity checks with synthetic source-order vectors."""
from hashlib import sha256
import unittest

import numpy as np

import verify_stage84_phy as audit


def sample(i=0, db=6):
    order = np.random.default_rng(audit.PERMUTATIONS+i).permutation(256)
    # Four payload errors in two packets, of which one passes CRC. The
    # receiver also flags an intact payload, making these masks non-nested.
    def vector(*slots):
        result = np.zeros(256, dtype=np.uint8)
        result[order[list(slots)]] = 1
        return np.packbits(result, bitorder="big").tobytes().hex()

    tx = sha256(f"source-{i}".encode()).hexdigest()
    rgb = sha256(f"image-{i}".encode()).hexdigest()
    stem = f"im{i:02d}_db{db}"
    image = dict(image_index=i, image_sha256=rgb, ids_sha256=tx)
    row = dict(stem=stem, image_index=i, snr_db=db, trial=0, symbols=1664, image_sha256=rgb,
               phy_sha256=sha256(stem.encode()).hexdigest(), tx_sha256=tx, rx_sha256="f"*64,
               perm_sha256=sha256(order.astype("<i8").tobytes()).hexdigest(),
               before_bits=vector(5, 69, 197, 130),
               crc_bits=vector(5, 69, 133, 197, 0, 64, 128, 192),
               oracle_bits=vector(5, 69, 133, 197, 2, 66, 130, 194),
               before=4, crc_masked=8, oracle_masked=8, crc_missed=1)
    return image, row


def protocol():
    return dict(images=40, snr_db=[6, 8], trials=[0], snr_indices=[0, 4], single_pass=True,
                packets=64, tokens_per_packet=4, payload_bits=40, crc="CRC11", convolution=["101", "111"],
                termination=False, modulation="16-QAM", demapping="APP", perm_base=84_100_000_000,
                noise_base=84_000_000_000, label_airtime_included=False, feedback_included=False,
                header_included=False, coded_bits=102, padding_bits=2, channel_symbols_per_packet=26,
                forward_symbols_per_frame=1664)


def grid():
    images = [sample(i)[0] for i in range(40)]
    rows = [sample(i, s)[1] for i in range(40) for s in (6, 8)]
    return images, rows


def comparison(rows):
    zero = dict.fromkeys(audit.KEYS, 0)
    return dict(stage=84, complete=True, all_checks_passed=True, frames=80, positions_per_array=20480,
                cpu_only=True, threads=1, versions=dict(numpy="1.26.4", tensorflow="2.15.1", sionna="0.19.2"),
                source_phy_sha256=audit.PANEL, replay_sha256=audit.REPLAY, tf_internal_sha256=audit.TF_MODULE,
                controls=[], mismatches=zero, rows=[dict(r, mismatches=zero.copy()) for r in rows])


class TestPacketAudit(unittest.TestCase):
    def test_bit_order(self):
        self.assertEqual(np.flatnonzero(audit.bits("8"+"0"*62+"1")).tolist(), [0, 255])

    def test_bad_map_width_or_syntax(self):
        for x in ("0"*63, "0"*65, "0"*63+"z", "\n"*64, None):
            with self.assertRaises(ValueError):
                audit.bits(x)

    def test_false_positive_and_miss(self):
        image, row = sample()
        stats = audit.check_row(row, image)
        self.assertEqual((stats["flagged_damaged"], stats["flagged_clean"], stats["passed_damaged"],
                          stats["passed_clean"]), (1, 1, 1, 61))
        self.assertEqual(stats["crc_intact_positions"], 5)

    def test_undamaged_frame(self):
        image, row = sample()
        row.update(before_bits="0"*64, oracle_bits="0"*64, crc_bits="0"*64,
                   before=0, crc_masked=0, oracle_masked=0, crc_missed=0, rx_sha256=row["tx_sha256"])
        self.assertEqual(audit.check_row(row, image)["passed_clean"], 64)

    def test_crc_must_cover_all_four_slots(self):
        image, row = sample()
        row.update(crc_bits=row["before_bits"], crc_masked=4, crc_missed=0)
        with self.assertRaisesRegex(ValueError, "CRC flag"):
            audit.check_row(row, image)

    def test_oracle_recomputed_from_errors(self):
        image, row = sample()
        row.update(oracle_bits=row["crc_bits"])
        with self.assertRaisesRegex(ValueError, "oracle"):
            audit.check_row(row, image)

    def test_reject_inconsistent_counts(self):
        image, row = sample()
        for field in ("before", "crc_masked", "oracle_masked", "crc_missed"):
            with self.assertRaisesRegex(ValueError, "position counts"):
                audit.check_row(dict(row, **{field: row[field]+1}), image)

    def test_no_equal_digest_with_errors(self):
        image, row = sample()
        with self.assertRaisesRegex(ValueError, "exact-ID"):
            audit.check_row(dict(row, rx_sha256=row["tx_sha256"]), image)

    def test_source_checks(self):
        image, row = sample(39, 8)
        for key in ("perm_sha256", "tx_sha256", "image_sha256"):
            with self.assertRaises(ValueError):
                audit.check_row(dict(row, **{key: "0"*64}), image)

    def test_budget_and_noise_coordinates(self):
        self.assertEqual(audit.verify_budget(protocol()), 80*64)

    def test_reject_alternate_wire_format(self):
        for field, value in (("forward_symbols_per_frame",1632), ("padding_bits",0), ("termination",True),
                             ("snr_indices",[0,1]), ("feedback_included",True), ("noise_base",0)):
            with self.assertRaises(ValueError):
                audit.verify_budget(dict(protocol(), **{field:value}))

    def test_budget_per_snr(self):
        images, rows = grid()
        summary = audit.verify_grid(rows[::-1], images)
        self.assertEqual(summary["6"], summary["8"])
        self.assertEqual(summary["6"]["symbols"], 40*64*26)
        self.assertEqual(summary["8"]["wire_bits"], 40*64*104)

    def test_same_size_grid_with_duplicate(self):
        images, rows = grid()
        with self.assertRaisesRegex(ValueError, "unique receptions"):
            audit.verify_grid(rows[:-1]+[rows[0]], images)

    def test_archive_cannot_be_reassigned(self):
        images, rows = grid()
        rows[-1]["phy_sha256"] = rows[0]["phy_sha256"]
        with self.assertRaisesRegex(ValueError, "repeated archive"):
            audit.verify_grid(rows, images)

    def test_sionna_order_independent(self):
        _, rows = grid()
        self.assertTrue(audit.check_replay(comparison(rows[::-1]), dict(controls=[],rows=rows)))

    def test_sionna_zero_total_cannot_hide_mismatch(self):
        _, rows = grid()
        replay = comparison(rows)
        replay["rows"][3]["mismatches"]["received"] = 1
        with self.assertRaisesRegex(ValueError, "Sionna row"):
            audit.check_replay(replay, dict(controls=[],rows=rows))

    def test_sionna_must_cover_every_coordinate(self):
        _, rows = grid()
        replay = comparison(rows)
        replay["rows"][2] = replay["rows"][3]
        with self.assertRaisesRegex(ValueError, "Sionna grid"):
            audit.check_replay(replay, dict(controls=[],rows=rows))

    def test_sionna_crc_crosscheck(self):
        _, rows = grid()
        replay = comparison(rows)
        replay["rows"][2]["crc_bits"] = replay["rows"][2]["oracle_bits"]
        with self.assertRaisesRegex(ValueError, "Sionna row"):
            audit.check_replay(replay, dict(controls=[],rows=rows))


if __name__ == "__main__":
    unittest.main()
