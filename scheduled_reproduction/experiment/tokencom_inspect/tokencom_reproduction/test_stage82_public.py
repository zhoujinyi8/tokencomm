"""Synthetic in-memory tests of the reference-only packet-mask comparison."""
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import export_stage82_public as export
import verify_stage82_public as public


def hexmap(x):
    return f"{x:064x}"


def token(x):
    return np.array([(x >> i) & 1 for i in range(255, -1, -1)], dtype="<i4")


def scores(delta):
    return dict(psnr_raw=18.+delta, lpips_normalized=.25-delta, clip_clipped=.7+delta)


def sample():
    """Both conditions fix one original error. They spoil different intact positions."""
    seeds = public.SEEDS
    pairs = [f"{x}_vs_{y}" for x, y in combinations(seeds, 2)]
    pins = dict(stage81_plan=public.PLAN, stage82_plan=public.PLAN82,
                stage81_score_lock=public.LOCK81, stage82_score_lock=hexmap(100))
    archive = []
    cases, local, crc_rows, signals = [], {}, [], {}
    crc = dict(stage=81, trials=public.TRIALS, seeds=seeds, rows=crc_rows, signals=signals)
    docs = dict(stage81_plan=dict(cases=cases), stage82_plan=dict(cases=cases),
                stage81_factorial_rows=dict(rows=archive), stage81_public_rows=crc)
    for stage in (81, 82):
        oracle = stage == 82
        audit = dict(case_sha256={}, groups={}, seed_pairs={}, reported_dropped_steps=300,
                     mask_pairs_crc_to_oracle={}, mask_coverage={})
        docs[f"stage{stage}_token_audit"] = audit
        docs[f"stage{stage}_score_summary"] = dict(case_sha256={})
        for snr in ("6.0", "8.0"):
            marked = 4 if oracle else 8
            spoiled = 1 if oracle else 2
            counts = dict(before=50, after=50*spoiled, repaired=50, spoiled=50*spoiled,
                          masked=50*marked, masked_correct=50*(marked-spoiled), unmasked_errors=0,
                          changed_ids=50*(1+spoiled))
            audit["groups"][snr] = {str(z): counts for z in seeds}
            neither = dict(frames=50, tokens=12800, masked=50*marked, changed_ids=0, changed_frames=0,
                           changed_correctness=0, newly_correct=0, newly_wrong=0, both_wrong_different=0,
                           changed_fraction_of_mask=0.)
            audit["seed_pairs"][snr] = {p: neither for p in pairs}
            audit["mask_coverage"][snr] = dict(frames=50, tokens=12800, crc=400, oracle=200, crc_only=200,
                                                oracle_only=0, both=200, neither=12400)
            audit["mask_pairs_crc_to_oracle"][snr] = dict(
                frames=150, tokens=38400, masked=1200, changed_ids=450, changed_frames=150,
                changed_correctness=450, newly_correct=300, newly_wrong=150, both_wrong_different=0,
                changed_fraction_of_mask=.375)
    # 200 unused archive records in the four other SNR groups.
    archive.extend(dict(stem=f"outside-{j}") for j in range(200))
    for s, i, t in product(public.SNRS, range(10), public.TRIALS):
        st = public.stem(s, i, t)
        delta = .025 if s == 6 else -.0125
        signals[st] = dict(before=hexmap(1), mask=hexmap(255), changed={p: hexmap(0) for p in pairs})
        paths = {"direct": dict(scores(0.), after_bits=hexmap(1)),
                 public.CRC: dict(scores(0.), after_bits=hexmap(18)),
                 public.ORACLE: dict(scores(delta), after_bits=hexmap(4))}
        archive.append(dict(stem=st, mask_crc=hexmap(255), mask_oracle=hexmap(15), paths=paths,
                            diffs=dict(mask_without=hexmap(22))))
        for z in seeds:
            key = f"{st}_seed{z}"
            case = dict(key=key, stem=st, image_index=i, trial=t, snr_db=float(s), seed=z,
                        image_sha256=hexmap(i), reference_sha256=hexmap(1000+i))
            cases.append(case)
            for stage in (81, 82):
                oracle = stage == 82
                spoiled, masked = (1, 4) if oracle else (2, 8)
                out = token(4 if oracle else 18)
                record = dict(key=key, image_index=i, trial=t, snr_db=float(s), seed=z,
                              before=1, masked=masked, repaired=1, spoiled=spoiled, after=spoiled,
                              masked_correct=masked-spoiled, ter_af=(masked-spoiled)/256, unmasked_errors=0,
                              steps=1, dropped_steps=1, dummy_label=0, changed_vs_historical=0,
                              probe_999_exact=True if (t, i, z) == (1, 0, seeds[0]) else None)
                score = dict(direct=dict(scores(0.), ids_sha256=public.sha(token(1).tobytes()),
                                         pixel_sha256=hexmap(123), stage80_cache_sha256=hexmap(234)),
                             generated=dict(scores(delta if oracle else 0.), ids_sha256=public.sha(out.tobytes()),
                                            pixel_sha256=hexmap(stage)))
                local[stage, key] = (out, record, score)
                docs[f"stage{stage}_token_audit"]["case_sha256"][key] = hexmap(stage)
                if not oracle:
                    crc_rows.append(dict(record, after_bits=hexmap(18), direct=scores(0.), generated=scores(0.)))
    with patch.object(export, "frame", return_value=(token(0), token(1), token(255).astype(bool),
                                                    token(15).astype(bool))), \
         patch.object(export, "local_case", side_effect=lambda _p, stage, c, *_: local[stage, c["key"]]):
        doc = export.extract(Path("."), docs, pins)
    look = {c["key"]: c for c in cases}
    hist = {r["stem"]: r for r in archive}
    for a, b in zip(crc_rows, doc["rows"]):
        c = look[a["key"]]
        st = c["stem"]
        for stage, row in ((81, a), (82, b)):
            h = public.score_receipt(c, stage, row, b, row, b, doc["signals"][st], hist[st], pins, hexmap(stage))
            docs[f"stage{stage}_score_summary"]["case_sha256"][a["key"]+".json"] = h
    return doc, docs, pins


class PublicMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = sample()

    def test_full_recompute(self):
        result = public.analyze(*self.example)
        self.assertEqual((result["matched_pairs"], result["score_receipts_verified"]), (300, 600))
        a = result["by_snr"]["6"]
        self.assertEqual(a["masks"]["crc_only"], 200)
        self.assertEqual(a["transitions"]["masked"], 1200)
        self.assertEqual(a["transitions"]["newly_correct"], 300)
        self.assertEqual(a["oracle_counts"]["masked_correct"], 450)
        self.assertAlmostEqual(a["oracle_minus_crc"]["residual_ter"]["mean"], -1/256)
        self.assertAlmostEqual(a["oracle_minus_direct"]["residual_ter"]["mean"], 0)
        self.assertAlmostEqual(a["oracle_minus_crc"]["clip_clipped"]["mean"], .025)
        self.assertAlmostEqual(a["oracle_minus_crc"]["clip_clipped"]["ci95"][1], .025)
        self.assertEqual(a["oracle_minus_crc"]["clip_clipped"]["better_images"], 10)
        self.assertAlmostEqual(result["oracle_effect_8_minus_6"]["clip_clipped"]["mean"], -.0375)

    def test_bitmap_order_and_range(self):
        self.assertEqual(export.bitmap(token((1 << 255) | 5).astype(bool)), "8"+"0"*62+"5")
        for bad in (-1, 1024):
            x = token(0)
            x[1] = bad
            with self.assertRaisesRegex(ValueError, "token array"):
                export.raw_ids(x)

    def test_non_nested_masks(self):
        m = public.mask_counts(1, 240, 15)
        self.assertEqual((m["crc_only"], m["oracle_only"], m["crc_missed_errors"]), (4, 4, 1))
        self.assertEqual(public.transition(1, 16, 17, 255)["masked"], 8)
        with self.assertRaisesRegex(ValueError, "impossible"):
            public.transition(1, 16, 17, 15)

    def test_spurious_or_missed_packets(self):
        for oracle in (2, 30, 255):
            with self.assertRaisesRegex(ValueError, "packet"):
                public.mask_counts(1, 15, oracle)

    def test_change_to_another_wrong_id(self):
        tally = public.tally([public.transition(7, 11, 13, 15)])
        self.assertEqual((tally["newly_correct"], tally["newly_wrong"], tally["both_wrong_different"]), (1, 1, 1))

    def test_indirect_contradiction(self):
        chain = [(a, b, 0) for a, b in zip(range(1, 7), range(2, 8))]
        with self.assertRaisesRegex(ValueError, "transitive"):
            public.check_equalities(chain + [(1, 7, 1)])

    def test_wrong_token_condition(self):
        d, inputs, pins = deepcopy(self.example)
        d["rows"][0]["dropped_steps"] = 0
        with self.assertRaisesRegex(ValueError, "class conditioning"):
            public.analyze(d, inputs, pins)

    def test_incorrect_historical_score(self):
        d, inputs, pins = deepcopy(self.example)
        d["rows"][0]["generated"]["psnr_raw"] += .002
        with self.assertRaisesRegex(ValueError, "historical score"):
            public.analyze(d, inputs, pins)

    def test_nonhistorical_score_alteration(self):
        d, inputs, pins = deepcopy(self.example)
        d["rows"][1]["generated"]["clip_clipped"] += 1e-8
        with self.assertRaisesRegex(ValueError, "score receipt"):
            public.analyze(d, inputs, pins)

    def test_signals_tampered(self):
        d, inputs, pins = deepcopy(self.example)
        d["rows"][1]["changed_vs_crc_bits"] = hexmap(0)
        with self.assertRaisesRegex(ValueError, "transition"):
            public.analyze(d, inputs, pins)

    def test_incomplete_panel(self):
        d, inputs, pins = deepcopy(self.example)
        d["rows"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            public.analyze(d, inputs, pins)

    def test_different_mask_denominator(self):
        d, inputs, pins = deepcopy(self.example)
        inputs["stage82_token_audit"]["mask_pairs_crc_to_oracle"]["6.0"]["masked"] = 600
        with self.assertRaisesRegex(ValueError, "summary"):
            public.analyze(d, inputs, pins)


if __name__ == "__main__":
    unittest.main()
