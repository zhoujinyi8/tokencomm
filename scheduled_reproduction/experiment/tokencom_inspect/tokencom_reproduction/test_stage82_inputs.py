"""In-memory packet, provenance and full-panel checks. No model or private files."""
from io import BytesIO
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import numpy as np

import audit_stage82_inputs as a


def fixture():
    cases = []
    for t, i, z, s in product(a.ORDER, range(10), a.SEEDS, a.SNR):
        stem = f"snr{a.SNR[s]}_image{i:02d}_trial{t}"
        cases.append(dict(stem=stem, key=f"{stem}_seed{z}", image_index=i, trial=t, seed=z, snr_db=s))
    old = dict(cases=cases, seeds=list(a.SEEDS), images=10, snr_db=list(a.SNR), trials=list(a.TRIALS),
               expected_cases=300, threads=4, shards=3, generation_parameters={}, weights={},
               author_source_sha256={}, source_sha256={}, stage79_plan_sha256="previous_plan",
               stage79_audit_sha256="previous_audit", stage79_runner_sha256="previous_runner")
    prior = dict(old, stage=81, runner_sha256="generator")
    plan = dict(old, stage=82, path=a.ARM, mask_field=a.MASK, class_mode=0, dummy_label=0,
                trial_order=a.ORDER, new_generations=300, reused_from_stage79=0, probe_count=2,
                stage80_plan_sha256=a.crc.PLAN80_HASH, stage80_audit_sha256=a.crc.AUDIT80_HASH,
                stage80_public_sha256=a.crc.PUBLIC80_HASH, stage81_generator_sha256="generator")
    return old, prior, plan


def ids(*changes):
    result = [0] * 256
    for i, value in changes:
        result[i] = value
    return tuple(result)


TX = ids()
RX = ids((0, 1), (4, 2))
ORACLE = ids((1, 9), (5, 4))
CRC = ids((1, 7), (4, 2), (8, 5))
SRC = dict(tx=TX, rx=RX, mask=tuple(i < 8 for i in range(256)),
           crc_mask=tuple(i < 4 or 8 <= i < 12 for i in range(256)),
           reference=ORACLE, reference_steps=17)


def example(cases, index, output=ORACLE):
    c = cases[index]
    array = np.array(output, dtype="<i4")
    buf = BytesIO()
    np.savez_compressed(buf, ids=array)
    raw = buf.getvalue()
    counts = a.recount(TX, RX, SRC["mask"], output)
    row = dict(c, **counts, origin="fresh", plan_sha256="frozen", ids_sha256=a.digest(array.tobytes()),
               array_sha256=a.digest(raw), steps=17, dropped_steps=17, dummy_label=0, shard=(index // 2) % 3,
               probe_999_exact=True if index in (0, 1) else None,
               changed_vs_historical=sum(x != y for x, y in zip(output, ORACLE)))
    return row, raw


class PacketTests(unittest.TestCase):
    def test_interleaving_restored_before_counting(self):
        permutation = list(reversed(range(256)))
        mask = a.packet_mask(TX, ids((255, 1), (191, 2), (254, 3)), permutation)
        self.assertEqual({i for i, flag in enumerate(mask) if flag}, {255, 191, 127, 63, 254, 190, 126, 62})

    def test_empty_and_full_packet_masks(self):
        self.assertFalse(any(a.packet_mask(TX, TX, list(range(256)))))
        self.assertTrue(all(a.packet_mask(TX, (1,) * 64 + (0,) * 192, list(range(256)))))

    def test_bad_interleaver(self):
        for p in (list(range(255)), [0] * 256, [False] + list(range(1, 256))):
            with self.assertRaisesRegex(ValueError, "bad packet permutation"):
                a.packet_mask(TX, RX, p)


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.old, self.prior, self.plan = fixture()
        self.cases = self.plan["cases"]

    def test_parent_and_generation_controls(self):
        self.assertEqual(len(a.check_plan(self.plan, self.old, self.prior)), 300)
        for k, v in (("stage", 81), ("class_mode", False), ("class_mode", 1), ("dummy_label", 999),
                     ("mask_field", "crc_token_mask"), ("path", "oracle_with_cmi"), ("probe_count", 1),
                     ("stage80_audit_sha256", "bad"), ("stage81_generator_sha256", "bad"),
                     ("generation_parameters", {"step": 9}), ("trial_order", [0, 1, 2, 3, 4])):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                a.check_plan(dict(self.plan, **{k: v}), self.old, self.prior)

    def test_reversed_grid_even_if_parents_agree(self):
        cases = list(reversed(self.cases))
        with self.assertRaisesRegex(ValueError, "grid order"):
            a.check_plan(dict(self.plan, cases=cases), dict(self.old, cases=cases), dict(self.prior, cases=cases))

    def test_no_class_receipts_and_probes(self):
        for i in (0, 1, 2, 5, 299):
            row, raw = example(self.cases, i)
            result = a.verify_new(i, self.cases[i], "frozen", SRC, row, raw)
            self.assertEqual(result[0], ORACLE)
            self.assertEqual(result[1]["unmasked_errors"], 0)
            for k, val in (("probe_999_exact", None if i < 2 else True), ("dropped_steps", 16),
                           ("origin", "reused"), ("dummy_label", 999), ("shard", True),
                           ("plan_sha256", "other"), ("masked_correct", 0), ("before", 3),
                           ("repaired", 1), ("spoiled", 0), ("array_sha256", "different")):
                with self.subTest(i=i, k=k), self.assertRaises(ValueError):
                    a.verify_new(i, self.cases[i], "frozen", SRC, dict(row, **{k: val}), raw)

    def test_first_seed_must_match_ids_even_when_receipt_records_the_difference(self):
        row, raw = example(self.cases, 0, TX)
        with self.assertRaisesRegex(ValueError, "historical oracle mismatch"):
            a.verify_new(0, self.cases[0], "frozen", SRC, row, raw)

    def test_first_seed_must_match_steps(self):
        row, raw = example(self.cases, 0)
        row.update(steps=15, dropped_steps=15)
        with self.assertRaisesRegex(ValueError, "historical oracle mismatch"):
            a.verify_new(0, self.cases[0], "frozen", SRC, row, raw)

    def test_other_seed_can_differ(self):
        row, raw = example(self.cases, 2, TX)
        out, stats = a.verify_new(2, self.cases[2], "frozen", SRC, row, raw)
        self.assertEqual(out, TX)
        self.assertEqual(stats["changed_vs_historical"], 2)

    def test_edited_unmasked_token(self):
        row, raw = example(self.cases, 0)
        mask = tuple(i < 5 for i in range(256))
        with self.assertRaisesRegex(ValueError, "unmasked ID"):
            a.verify_new(0, self.cases[0], "frozen", dict(SRC, mask=mask), row, raw)

    def test_orphan_array_does_not_count(self):
        folder = MagicMock()
        folder.glob.return_value = [Path(self.cases[0]["key"] + ".npz")]
        folder.__truediv__.return_value.is_file.return_value = False
        self.assertEqual(a.collect(self.cases[:1], {}, "frozen", folder), ({}, {}, 0))

    def test_unexpected_receipt_rejected(self):
        folder = MagicMock()
        folder.glob.return_value = [Path("unexpected.json")]
        with self.assertRaisesRegex(ValueError, "unexpected file"):
            a.collect(self.cases, {}, "frozen", folder)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.cases = fixture()[-1]["cases"]
        self.inputs = {c["stem"]: SRC for c in self.cases}
        self.previous = {c["key"]: (CRC, a.recount(TX, RX, SRC["crc_mask"], CRC)) for c in self.cases}
        self.fresh = {c["key"]: (ORACLE, a.recount(TX, RX, SRC["mask"], ORACLE)) for c in self.cases}

    def test_full_panel_recounts_union_and_changes(self):
        result = a.full_summary(self.cases, self.inputs, self.fresh, self.previous)
        self.assertTrue(result["all_checks_passed"])
        self.assertEqual(result["reported_probe_999_exact"], 2)
        self.assertEqual(result["historical_baseline"]["path"], a.ARM)
        self.assertEqual(result["historical_baseline"]["exact_frames"], 100)
        for snr in ("6.0", "8.0"):
            coverage = result["mask_coverage"][snr]
            self.assertEqual(coverage, dict(frames=50, tokens=12800, crc=400, oracle=400,
                                            both=200, crc_only=200, oracle_only=200, neither=12200))
            changed = result["mask_pairs_crc_to_oracle"][snr]
            self.assertEqual(changed["masked"], 1800)
            self.assertEqual(changed["changed_ids"], 600)
            self.assertEqual(changed["newly_correct"], 300)
            self.assertEqual(changed["newly_wrong"], 150)
            self.assertEqual(changed["both_wrong_different"], 150)

    def test_invalid_net_repair_count(self):
        self.previous[self.cases[0]["key"]][1]["after"] += 1
        with self.assertRaisesRegex(ValueError, "transition mismatch"):
            a.paired_counts(self.cases, self.inputs, self.previous, self.fresh,
                            a.mask_coverage(self.cases, self.inputs))

    def test_change_outside_both_masks(self):
        key = self.cases[0]["key"]
        self.previous[key] = CRC[:-1] + (8,), self.previous[key][1]
        with self.assertRaisesRegex(ValueError, "unmasked ID"):
            a.paired_counts(self.cases, self.inputs, self.previous, self.fresh,
                            a.mask_coverage(self.cases, self.inputs))


if __name__ == "__main__":
    unittest.main()
