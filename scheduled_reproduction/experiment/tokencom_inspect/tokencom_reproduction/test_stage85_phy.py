"""Pure unit tests for distinct trials, padding and Sionna receipt checks."""
from hashlib import sha256
import unittest

import numpy as np

import verify_stage85_phy as v


def digest(s):
    return sha256(s.encode("ascii")).hexdigest()


def source(i):
    return dict(image_index=i, image_sha256=digest("image"+str(i)), ids_sha256=digest("tx"+str(i)))


def row(i=2, db=6, trial=1):
    p = np.random.default_rng(84_100_000_000+i).permutation(256)
    base = f"im{i:02d}_db{db}"
    stem = base + (f"_t{trial}" if trial else "")
    def mask(slots):
        bits = np.zeros(256,dtype=np.uint8)
        bits[p[slots]] = 1
        return np.packbits(bits, bitorder="big").tobytes().hex()
    return dict(stem=stem, image_index=i, snr_db=db, trial=trial, symbols=1664,
                image_sha256=source(i)["image_sha256"], tx_sha256=source(i)["ids_sha256"],
                phy_sha256=digest("physical"+stem), rx_sha256=digest("rx"+stem),
                perm_sha256=sha256(p.astype("<i8").tobytes()).hexdigest(),
                before=2, crc_masked=4, oracle_masked=4, crc_missed=2,
                before_bits=mask([1,193]), crc_bits=mask([2,66,130,194]), oracle_bits=mask([1,65,129,193]))


def grid():
    inputs = [source(i) for i in range(40)]
    frames = [row(i,db,t) for t in range(5) for db in (6,8) for i in range(40)]
    return frames[80:], frames[:80], inputs


def receipt(rows):
    zero = dict.fromkeys(v.base.KEYS, 0)
    return dict(stage=85, complete=True, all_checks_passed=True, cpu_only=True, threads=1,
                versions=dict(numpy="1.26.4", tensorflow="2.15.1", sionna="0.19.2"),
                source_phy_sha256=v.PANEL, controls=[], replay_sha256=v.REPLAY,
                tf_internal_sha256=v.base.TF_MODULE, frames=320, positions_per_array=81920,
                rows=[dict(r, mismatches=zero.copy()) for r in rows], mismatches=zero)


class TestTrialExtension(unittest.TestCase):
    def test_no_seed_reuse_across_five_trials(self):
        self.assertEqual(v.check_seeds(100_001_000), 25600)

    def test_reject_old_proposed_stride_that_overlaps_permutation(self):
        with self.assertRaisesRegex(ValueError, "noise and permutation collision"):
            v.check_seeds(100_000_000)

    def test_reject_identical_packet_seeds(self):
        with self.assertRaisesRegex(ValueError, "repeated packet noise"):
            v.check_seeds(0)

    def test_no_extra_frames_counted(self):
        rows, previous, inputs = grid()
        result = v.verify_grid(rows[::-1], previous, inputs)
        for db in ("6", "8"):
            self.assertEqual(result[db]["frames"],160)
            self.assertEqual(result[db]["symbols"],266240)
            self.assertEqual(result[db]["positions"],40960)
            self.assertEqual(result[db]["crc_missed"],320)
            self.assertEqual(result[db]["passed_damaged"],160)

    def test_missed_packet_has_multiple_errors(self):
        counts = v.check_row(row(), source(2))
        self.assertEqual(counts["passed_damaged"],1)
        self.assertEqual(counts["crc_missed"],2)
        self.assertEqual(counts["flagged_clean"],1)

    def test_reject_repeated_or_out_of_range_trial(self):
        for trial in (0,5,False,1.0):
            with self.assertRaisesRegex(ValueError,"new trial"):
                v.check_row(row(trial=trial),source(2))

    def test_reject_mismatched_stem(self):
        with self.assertRaisesRegex(ValueError,"frame identity"):
            v.check_row(dict(row(),stem="im02_db6_t3"),source(2))

    def test_reject_partial_packet_in_trial_four(self):
        record=row(trial=4)
        with self.assertRaisesRegex(ValueError,"CRC flag"):
            v.check_row(dict(record, crc_bits=record["before_bits"]),source(2))

    def test_reject_nonunique_new_trial(self):
        rows, previous, inputs = grid()
        with self.assertRaisesRegex(ValueError,"320 unique"):
            v.verify_grid(rows[:-1]+[rows[0]],previous,inputs)

    def test_reject_reused_initial_archive(self):
        rows, previous, inputs = grid()
        rows[0]["phy_sha256"]=previous[0]["phy_sha256"]
        with self.assertRaisesRegex(ValueError,"reused transmission"):
            v.verify_grid(rows,previous,inputs)

    def test_paired_transmission_inputs_unchanged(self):
        rows, previous, inputs = grid()
        for key in ("perm_sha256","tx_sha256","image_sha256","symbols"):
            one = dict(rows[0])
            one[key]=0
            with self.assertRaisesRegex(ValueError,"transmitter, order"):
                v.verify_grid([one]+rows[1:],previous,inputs)

    def test_check_new_sionna_rows(self):
        rows,_,_ = grid()
        self.assertTrue(v.check_replay(receipt(rows[::-1]),dict(controls=[],rows=rows)))

    def test_wrong_sionna_source_and_replayed_trial(self):
        rows,_,_ = grid()
        panel = dict(controls=[],rows=rows)
        d = receipt(rows)
        with self.assertRaisesRegex(ValueError,"replay provenance"):
            v.check_replay(dict(d,source_phy_sha256=v.base.PANEL),panel)
        d["rows"][0]=d["rows"][1]
        with self.assertRaisesRegex(ValueError,"replay coverage"):
            v.check_replay(d,panel)

    def test_verify_per_frame_sionna_masks_with_zero_reported_differences(self):
        rows,_,_ = grid()
        report=receipt(rows)
        report["rows"][1]["oracle_bits"]="0"*64
        with self.assertRaisesRegex(ValueError,"Sionna row"):
            v.check_replay(report,dict(controls=[],rows=rows))


if __name__ == "__main__":
    unittest.main()
