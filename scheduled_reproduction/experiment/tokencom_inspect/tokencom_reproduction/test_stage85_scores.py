"""Independent synthetic checks for the direct-score archive, with no model or assets."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_stage85_scores as v


def encode(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def pin(doc):
    return sha256(encode(doc)).hexdigest()


def sample(i=0, s=6, t=1):
    frame = dict(image_index=i, snr_db=s, trial=t, stem=f"im{i:02d}_db{s}_t{t}", before=3,
                 before_bits=f"{7:064x}", tx_sha256="1"*64, rx_sha256="2"*64, phy_sha256="3"*64,
                 image_sha256=f"{i:064x}")
    original = dict(image_index=i, ids_sha256="1"*64, image_sha256=f"{i:064x}")
    return frame, original


def receipt(frame, lock="7"*64):
    score = dict(psnr_raw=20., lpips_normalized=0.2, clip_clipped=.75, pixel_sha256="8"*64)
    return dict(stage=85, role="direct", stem=frame["stem"], image_index=frame["image_index"],
                snr_db=frame["snr_db"], trial=frame["trial"], phy_sha256=frame["phy_sha256"],
                ids_sha256=frame["rx_sha256"], image_sha256=frame["image_sha256"], errors=frame["before"],
                lock_sha256=lock, score=score, score_sha256=pin(score))


class ScoreChecks(unittest.TestCase):
    def setUp(self):
        self.frame, self.image = sample()
        self.rec = receipt(self.frame)

    def validate(self, change, expected=None):
        row = dict(self.rec, **change)
        return v.validate(self.frame, self.image, "7"*64, row, pin(row) if expected is None else expected)

    def test_metrics(self):
        self.assertEqual(self.validate({}), dict(residual_ter=3/256, psnr_raw=20.,
                                                lpips_normalized=.2, clip_clipped=.75))

    def test_reject_hash_mismatch(self):
        with self.assertRaises(ValueError):
            self.validate({}, "0"*64)

    def test_reject_reassignment(self):
        for change in (dict(trial=0), dict(role="generated"), dict(stem="im00_db6_t4"),
                       dict(snr_db=8), dict(image_index=2), dict(phy_sha256="5"*64),
                       dict(ids_sha256="4"*64), dict(lock_sha256="4"*64), dict(image_sha256="6"*64)):
            with self.assertRaises(ValueError):
                self.validate(change)

    def test_metrics_and_raw_pixel_pin(self):
        for change in (dict(clip_clipped=1.1), dict(lpips_normalized=-.001), dict(psnr_raw=False),
                       dict(pixel_sha256="X"*64), dict(redacted_path="omitted")):
            score = dict(self.rec["score"], **change)
            with self.assertRaises(ValueError):
                self.validate(dict(score=score, score_sha256=pin(score)))

    def test_score_pin(self):
        with self.assertRaises(ValueError):
            self.validate(dict(score=dict(self.rec["score"], psnr_raw=22.)))

    def test_public_bit_count(self):
        self.frame["before_bits"] = "0"*64
        with self.assertRaises(ValueError):
            self.validate({})

    def test_strict_numeric_types(self):
        with self.assertRaises(ValueError):
            self.validate(dict(errors=3.))
        with self.assertRaises(ValueError):
            self.validate(dict(trial=True))

    def test_only_clean_frames_match_source_hash(self):
        self.frame["rx_sha256"] = self.frame["tx_sha256"]
        with self.assertRaises(ValueError):
            self.validate(dict(ids_sha256=self.frame["rx_sha256"]))

    def test_expected_pin_for_input_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_bytes(encode(self.rec))
            self.assertEqual(v.read(tmp, "sample", pin(self.rec))[0], self.rec)
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                v.read(tmp, "sample", pin(self.rec))


class CoverageChecks(unittest.TestCase):
    def setUp(self):
        old = dict(stage=84, threads=4, stage79_scorer_sha256="5"*64, convention="test",
                   weight_sha256={"vq":"6"*64})
        images = dict(rows=[sample(i)[1] for i in range(40)], vqgan_sha256="6"*64, tokens_sha256="2"*64)
        self.phy = dict(stage=85, complete=True, all_checks_passed=True, images_sha256=v.IMAGES,
                        tokens_sha256=images["tokens_sha256"],
                        rows=[sample(*args)[0] for args in product(range(40), (6, 8), (1, 2, 3, 4))])
        lock = v.expected_lock(old, images, pin(self.phy))
        records = {f["stem"]: receipt(f, pin(lock)) for f in self.phy["rows"]}
        self.data = dict(stage=85, complete=True, role="direct", cases=320, lock=lock, lock_sha256=pin(lock),
                         records=records, case_sha256={k:pin(item) for k,item in records.items()})
        self.files = dict(stage84_score_lock=old, stage84_images=images, stage85_phy=self.phy,
                          stage85_scores=self.data)

    def run_check(self):
        with TemporaryDirectory() as tmp, patch.object(v, "read",
                side_effect=lambda folder, name, *args: (self.files[name], pin(self.files[name]))):
            return v.check(tmp)

    def test_grid(self):
        self.assertEqual(set(self.run_check()), {r["stem"] for r in self.phy["rows"]})

    def test_missing_frame(self):
        del self.data["records"]["im39_db8_t4"]
        with self.assertRaisesRegex(ValueError, "frame"):
            self.run_check()

    def test_mutated_record(self):
        self.data["records"]["im39_db8_t4"]["score"]["clip_clipped"] = .55
        with self.assertRaisesRegex(ValueError, "score|receipt"):
            self.run_check()

    def test_modified_score_lock(self):
        self.data["lock"]["threads"] = 2
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
