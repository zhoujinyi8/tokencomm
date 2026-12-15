"""Synthetic checks for supplied-class packet recovery. No models or disk data."""
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import audit_stage83_inputs as a
from test_stage82_inputs import CRC, ORACLE, RX, SRC, TX, example, fixture, ids

WITH_CLASS = ids((1, 10))


def panel():
    previous = dict(fixture()[2], runner_sha256="prior")
    plan = dict(previous, stage=83, path=a.ARM, class_mode=1, dummy_label=None, probe_count=0,
                stage82_plan_sha256=a.oracle.PLAN82_HASH, stage82_runner_sha256="prior",
                label_source_sha256=a.LABEL_HASH, class_labels=list(a.LABELS), runner_sha256="current")
    return previous, plan


def receipt(cases, index, output=WITH_CLASS):
    label = a.LABELS[cases[index]["image_index"]]
    src = dict(SRC, provided_label=label, reference=WITH_CLASS)
    row, raw = example(cases, index, output)
    row.update(path=a.ARM, class_mode=1, dummy_label=None, probe_999_exact=None, dropped_steps=0,
               conditioned_steps=row["steps"], provided_label=label,
               changed_vs_historical=sum(x != y for x, y in zip(output, WITH_CLASS)))
    return src, row, raw


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(class_name=f"c{i}", label=i) for i in range(10)]
        self.table = {r["class_name"]: z for r, z in zip(self.rows, a.LABELS)}

    def read(self, table):
        return a.label_map(f"IMAGENET_CLASS_IDS = {table!r}\n", self.rows)

    def test_global_labels_include_real_zero(self):
        self.assertEqual(self.read(self.table), list(a.LABELS))
        self.assertEqual(self.read(self.table)[0], 0)
        self.assertEqual(self.read(self.table)[1], 217)

    def test_local_label_or_boolean_rejected(self):
        for change in (dict(c1=1), dict(c0=False), dict(c1=217.0)):
            with self.assertRaisesRegex(ValueError, "class order"):
                self.read(dict(self.table, **change))

    def test_image_permutation_rejected(self):
        self.rows[1], self.rows[2] = self.rows[2], self.rows[1]
        with self.assertRaisesRegex(ValueError, "class order"):
            self.read(self.table)

    def test_ambiguous_class_map_rejected(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            a.label_map("IMAGENET_CLASS_IDS = {}\n" * 2, self.rows)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.previous, self.plan = panel()
        self.cases = self.plan["cases"]

    def test_matched_plan(self):
        self.assertEqual(len(a.check_plan(self.plan, self.previous)), 300)
        for k, v in (("stage", 82), ("class_mode", True), ("class_mode", 0), ("dummy_label", 0),
                     ("probe_count", False), ("probe_count", 2), ("mask_field", "crc_token_mask"),
                     ("stage82_plan_sha256", "different"), ("stage82_runner_sha256", "other"),
                     ("label_source_sha256", "bad"), ("class_labels", [False, *a.LABELS[1:]]),
                     ("class_labels", list(range(10))), ("path", "oracle_without_cmi"), ("threads", 16),
                     ("generation_parameters", {"step": 1}), ("cases", self.cases[::-1])):
            with self.subTest(field=k), self.assertRaises(ValueError):
                a.check_plan(dict(self.plan, **{k: v}), self.previous)

    def test_every_step_uses_the_expected_label(self):
        for i in (0, 1, 2, 6, 299):
            src, row, raw = receipt(self.cases, i)
            self.assertEqual(a.verify_new(i, self.cases[i], "frozen", src, row, raw)[0], WITH_CLASS)
            for k, v in (("class_mode", True), ("class_mode", 0), ("dummy_label", 0), ("probe_999_exact", True),
                         ("origin", "reused"), ("path", "oracle_without_cmi"), ("shard", False),
                         ("conditioned_steps", 16), ("dropped_steps", 1), ("dropped_steps", False),
                         ("provided_label", False), ("provided_label", 999), ("array_sha256", "other"),
                         ("plan_sha256", "other"), ("unmasked_errors", 1), ("changed_vs_historical", 3)):
                with self.subTest(i=i, k=k), self.assertRaises(ValueError):
                    a.verify_new(i, self.cases[i], "frozen", src, dict(row, **{k: v}), raw)

    def test_relabeling_both_source_and_receipt_is_detected(self):
        src, row, raw = receipt(self.cases, 6)
        with self.assertRaisesRegex(ValueError, "wrong supplied label"):
            a.verify_new(6, self.cases[6], "frozen", dict(src, provided_label=1), dict(row, provided_label=1), raw)

    def test_first_seed_requires_matching_ids_and_steps(self):
        src, row, raw = receipt(self.cases, 0, ORACLE)
        with self.assertRaisesRegex(ValueError, "historical"):
            a.verify_new(0, self.cases[0], "frozen", src, row, raw)
        src, row, raw = receipt(self.cases, 0)
        with self.assertRaisesRegex(ValueError, "historical"):
            a.verify_new(0, self.cases[0], "frozen", src, dict(row, steps=9, conditioned_steps=9), raw)

    def test_second_seed_can_differ(self):
        src, row, raw = receipt(self.cases, 2, ORACLE)
        ids, stats = a.verify_new(2, self.cases[2], "frozen", src, row, raw)
        self.assertEqual(ids, ORACLE)
        self.assertEqual(stats["changed_vs_historical"], 2)

    def test_unknown_case_and_orphan_array(self):
        folder = MagicMock()
        folder.glob.return_value = [Path(self.cases[0]["key"] + ".npz")]
        folder.__truediv__.return_value.is_file.return_value = False
        self.assertEqual(a.collect(self.cases[:1], {}, "frozen", folder), ({}, {}, 0))
        folder.glob.return_value = [Path("other.json")]
        with self.assertRaisesRegex(ValueError, "unexpected file"):
            a.collect(self.cases, {}, "frozen", folder)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.cases = panel()[1]["cases"]
        self.inputs = {c["stem"]: dict(SRC, reference=WITH_CLASS) for c in self.cases}
        self.supplied = {c["key"]: (CRC, a.recount(TX, RX, SRC["crc_mask"], CRC)) for c in self.cases}
        self.without = {c["key"]: (ORACLE, a.recount(TX, RX, SRC["mask"], ORACLE)) for c in self.cases}
        self.fresh = {c["key"]: (WITH_CLASS, a.recount(TX, RX, SRC["mask"], WITH_CLASS)) for c in self.cases}

    def summary(self):
        return a.full_summary(self.cases, self.inputs, self.fresh, self.supplied, self.without)

    def test_paired_counts_use_distinct_denominators(self):
        result = self.summary()
        self.assertTrue(result["all_checks_passed"])
        self.assertEqual(result["historical_baseline"]["exact_frames"], 100)
        self.assertEqual(result["historical_baseline"]["path"], a.ARM)
        self.assertEqual(result["reported_probe_999_exact"], 0)
        for snr in ("6.0", "8.0"):
            for key, n, repaired in (("mask_pairs_crc_to_oracle", 1800, 300),
                                     ("class_pairs_without_to_with", 1200, 150)):
                counts = result[key][snr]
                self.assertEqual(counts["masked"], n)
                self.assertEqual(counts["newly_correct"], repaired)
                self.assertEqual(counts["newly_wrong"], 0)
                self.assertEqual(counts["both_wrong_different"], 150)

    def test_invalid_change_for_class_comparison(self):
        self.without[self.cases[0]["key"]][1]["after"] += 1
        with self.assertRaisesRegex(ValueError, "Class transition mismatch"):
            self.summary()

    def test_invalid_change_for_mask_comparison(self):
        self.supplied[self.cases[0]["key"]][1]["after"] += 1
        with self.assertRaisesRegex(ValueError, "mask transition mismatch"):
            self.summary()

    def test_no_class_token_outside_packet_mask_cannot_change(self):
        key = self.cases[0]["key"]
        self.without[key] = ORACLE[:-1] + (20,), self.without[key][1]
        with self.assertRaisesRegex(ValueError, "unmasked ID"):
            self.summary()


if __name__ == "__main__":
    unittest.main()
