"""Synthetic positive and negative tests for the independent paired-data audit."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_stage87_pairs as v


def bits(prefix):
    return prefix.ljust(64, "0")


def sample(t=1, n=10):
    # Three input errors. CRC misses two in the first packet. The oracle
    # repairs one and spoils one. Error count alone cannot locate either.
    frames, generated, scores = {}, {}, {}
    doc = dict(stage=87, trial=t, analysis_plan_sha256=v.ANALYSIS, plan_sha256="1"*64,
               score_lock_sha256="2"*64, rows=[])
    for i, db, seed in product(range(n), (6, 8), (20261124, 20261125, 20261126)):
        stem = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
        key = f"{stem}_seed{seed}_c1"
        frame_hash = sha256(stem.encode()).hexdigest()
        image_hash = sha256(str(i).encode()).hexdigest()
        frames[stem] = dict(stem=stem, image_index=i, snr_db=db, trial=t, before=3, crc_missed=2,
                            crc_masked=8, oracle_masked=8, phy_sha256=frame_hash, image_sha256=image_hash,
                            before_bits=bits("301"), oracle_bits=bits("f0f"))
        counts = dict(ids_sha256="3"*64, after=4, masked=8, repaired=1, spoiled=2, steps=4, ter_af=6/256)
        control = dict(counts, key=key, stem=stem, seed=seed, image_index=i, snr_db=db,
                       class_mode=1, provided_label=v.LABELS[i % 10], phy_sha256=frame_hash,
                       before=3, unmasked_errors=2)
        generated.setdefault(stem, {"generated": {}})["generated"][key] = control
        metrics = dict(clip_clipped=0.75, psnr_raw=18.0, lpips_normalized=0.25)
        score = scores[key] = dict(key=key, role="generated", errors=4, score=dict(metrics))
        (score if t else score["score"]).update(ids_sha256="3"*64, source_sha256=image_hash)
        oracle = dict(metrics, repaired=1, spoiled=1, masked=8, steps=4, after=3,
                      ter_af=5/256, masked_correct=5, unmasked_errors=0, ids_sha256="4"*64,
                      pixel_sha256="5"*64, case_sha256="6"*64, score_sha256="7"*64,
                      repair_bits=bits("200"), spoil_bits=bits("004"))
        doc["rows"].append(dict(key=key, stem=stem, image_index=i, snr_db=db, trial=t, seed=seed,
                                before=3, phy_sha256=frame_hash, crc=dict(counts, **metrics), oracle=oracle))
    return doc, t, frames, generated, scores


class PairVerifierTest(unittest.TestCase):
    def test_trial_shapes_and_first_draw_layout(self):
        for t, n in [(1, 10), (1, 20), (1, 30), (1, 40), (2, 40), (3, 40), (4, 40), (0, 40)]:
            with self.subTest(trial=t, n=n):
                v.validate(*sample(t, n))

    def test_partial_or_unknown_trial(self):
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            v.validate(*sample(2, 20))
        for t in (True, 5, -1):
            with self.assertRaisesRegex(ValueError, "trial"):
                v.verify("unused", t)

    def test_duplicate_seed_or_wrong_frame(self):
        args = sample()
        args[0]["rows"][1] = args[0]["rows"][0].copy()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            v.validate(*args)
        for key, wrong in (("phy_sha256", "0"*64), ("trial", 0), ("before", 4),
                           ("provided_label", 42), ("stem", "im00_db8_t1")):
            args = sample()
            args[0]["rows"][0][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.validate(*args)

    def test_crc_fields_must_match_source(self):
        for key, wrong in (("ids_sha256", "8"*64), ("ter_af", 4/256), ("repaired", 2),
                           ("steps", 5), ("clip_clipped", 0.8), ("lpips_normalized", 0.250000001)):
            args = sample()
            args[0]["rows"][0]["crc"][key] = wrong
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "CRC mismatch"):
                v.validate(*args)

    def test_oracle_bitmaps_cannot_move_transition_to_unmasked_token(self):
        for k in ("repair_bits", "spoil_bits"):
            args = sample()
            args[0]["rows"][0]["oracle"][k] = bits("010")
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "outside"):
                v.validate(*args)

    def test_equal_counts_cannot_hide_wrong_transition_location(self):
        for k, invalid in (("repair_bits", "400"), ("spoil_bits", "001"), ("spoil_bits", "200")):
            args = sample()
            args[0]["rows"][0]["oracle"][k] = bits(invalid)
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "source error state"):
                v.validate(*args)

    def test_original_frame_must_be_covered(self):
        args = sample()
        args[2]["im00_db6_t1"]["oracle_bits"] = bits("0ff")
        with self.assertRaisesRegex(ValueError, "invalid offline mask"):
            v.validate(*args)

    def test_bad_digests_bit_width_or_case(self):
        for k, wrong in (("case_sha256", "b"*63), ("score_sha256", "A"*64),
                         ("pixel_sha256", "g"*64), ("ids_sha256", None), ("spoil_bits", "004"),
                         ("repair_bits", "0"*65)):
            args = sample()
            args[0]["rows"][0]["oracle"][k] = wrong
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "invalid"):
                v.validate(*args)

    def test_counts_steps_and_ter_are_derived(self):
        for k, wrong in (("repaired", True), ("spoiled", 2), ("after", 4), ("unmasked_errors", 1),
                         ("masked_correct", 6), ("steps", 3), ("ter_af", 3/256), ("masked", 12)):
            args = sample()
            args[0]["rows"][0]["oracle"][k] = wrong
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "offline transitions"):
                v.validate(*args)

    def test_nonfinite_or_impossible_cosine(self):
        for k, bad in (("psnr_raw", float("inf")), ("lpips_normalized", float("nan")), ("clip_clipped", 1.5)):
            args = sample()
            args[0]["rows"][0]["oracle"][k] = bad
            with self.subTest(k=k), self.assertRaises(ValueError):
                v.validate(*args)

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"trial": 1, "trial": 2}', object_pairs_hook=v.unique)

    def test_cli_and_optional_local_pins(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def save(name, obj):
                raw = json.dumps(obj).encode()
                (root/(name+".json")).write_bytes(raw)
                return sha256(raw).hexdigest()

            doc, _, frames, gen, scores = sample(1, 40)
            phy = save("stage85_phy", {"rows": list(frames.values())})
            scores_hash = save("stage86_t1_score_rows", {"scores": scores})
            public = save("stage86_t1_public_rows", {"frames": gen, "score_rows_sha256": scores_hash})
            analysis = doc["analysis_plan_sha256"] = save("stage87_analysis_plan", {"fake": 1})
            doc["plan_sha256"] = save("stage87_plan", {"fake": 2})
            doc["score_lock_sha256"] = save("stage87_score_lock", {"fake": 3})
            digest = save("stage87_t1_paired", doc)
            with patch.dict(v.PHY, {85: phy}), patch.dict(v.PUBLIC, {1: public}), patch.object(v, "ANALYSIS", analysis):
                output = StringIO()
                with patch("sys.argv", ["verify", "--trial", "1", "--evidence", temp]), redirect_stdout(output):
                    v.main()
                self.assertEqual(len(output.getvalue().splitlines()), 1)
                self.assertIn("40 images, 80 frames, 240 pairs", output.getvalue())
                self.assertIn(digest, output.getvalue())
                save("stage87_score_lock", {"fake": 4})
                with self.assertRaisesRegex(ValueError, "changed stage87_score_lock"):
                    v.verify(root, 1)
                (root/"stage87_score_lock.json").unlink()
                self.assertEqual(v.verify(root, 1), (doc, digest))
                save("stage86_t1_score_rows", {})
                with self.assertRaisesRegex(ValueError, "changed stage86_t1_score_rows"):
                    v.verify(root, 1)


if __name__ == "__main__":
    unittest.main()
