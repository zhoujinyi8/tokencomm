"""In-memory tests only. No models or experiment files are used."""
from copy import deepcopy
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import numpy as np

import export_stage83_public as export
import plot_stage83_public as plot
from test_stage82_public import hexmap, sample, token, scores
import verify_stage82_public as prev
import verify_stage83_public as v


def fixture():
    """CRC class effects are zero. Supplied class clears one remaining oracle error."""
    oracle, docs, pins82 = sample()
    pins = dict(pins82, stage80_plan=v.BASE, stage80_score_lock=hexmap(200),
                stage83_plan=v.PLAN83, stage83_score_lock=hexmap(300))
    cases = docs["stage82_plan"]["cases"]
    crc = docs["stage81_public_rows"]
    docs["stage80_public_rows"] = supplied = deepcopy(crc)
    supplied["stage"] = 80
    docs["stage82_public_rows"] = oracle
    docs["stage83_plan"] = dict(cases=cases)
    history = {r["stem"]: r for r in docs["stage81_factorial_rows"]["rows"]}
    for stage in (80, 83):
        docs[f"stage{stage}_token_audit"] = dict(case_sha256={})
        docs[f"stage{stage}_score_summary"] = dict(case_sha256={})
    a, b = docs["stage81_token_audit"], docs["stage83_token_audit"]
    a["class_pairs_without_to_with"] = {}
    b.update(reported_conditioned_steps=300, seed_pairs=docs["stage82_token_audit"]["seed_pairs"],
             class_pairs_without_to_with={}, mask_pairs_crc_to_oracle={}, groups={})
    for db in ("6.0", "8.0"):
        a["class_pairs_without_to_with"][db] = prev.tally([prev.transition(18, 18, 0, 255)]*150)
        b["class_pairs_without_to_with"][db] = prev.tally([prev.transition(4, 0, 4, 15)]*150)
        b["mask_pairs_crc_to_oracle"][db] = prev.tally([prev.transition(18, 0, 18, 255)]*150)
        b["groups"][db] = {str(z): dict(before=50, after=0, masked=200, masked_correct=200,
                                         repaired=50, spoiled=0, unmasked_errors=0) for z in v.SEEDS}

    inputs = {}
    for case, control, x, y in zip(cases, supplied["rows"], crc["rows"], oracle["rows"]):
        st, key = case["stem"], case["key"]
        h = history[st]
        x["changed_vs_cmi_bits"] = hexmap(0)
        delta = .012*(case["image_index"]-4) + (.01 if case["snr_db"] == 6 else -.03)
        metrics = scores(delta)
        row = dict(y, after=0, masked_correct=4, spoiled=0, ter_af=4/256, after_bits=hexmap(0),
                   generated=metrics, conditioned_steps=1, dropped_steps=0, class_mode=1,
                   provided_label=v.LABELS[case["image_index"]], path=v.O1)
        h["paths"][v.C1] = h["paths"][v.C0]
        h["paths"][v.O1] = dict(metrics, after_bits=hexmap(0))
        h["diffs"].update(crc_cmi=hexmap(0), oracle_cmi=hexmap(4), mask_with=hexmap(18))
        signal = oracle["signals"][st]
        direct = {k: signal["direct_hashes"][k] for k in prev.HASHES}
        generated = dict(ids_sha256=prev.sha(token(0).tobytes()), pixel_sha256=hexmap(83))
        for stage, arm, data, hashes in ((80, v.C1, control, y["crc_hashes"]), (83, v.O1, row, generated)):
            docs[f"stage{stage}_token_audit"]["case_sha256"][key] = hexmap(stage)
            digest, cache = v.score_receipt(case, arm, data, data, hashes, hashes,
                                            direct if stage == 80 else signal["direct_hashes"], h, pins, hexmap(stage))
            docs[f"stage{stage}_score_summary"]["case_sha256"][key+".json"] = digest
            if stage == 80:
                signal["direct_hashes"]["stage80_cache_sha256"] = cache
        for stage, data in ((81, x), (82, y)):
            digest = prev.score_receipt(case, stage, data, y, data, y, signal, h, pins82, hexmap(stage))
            docs[f"stage{stage}_score_summary"]["case_sha256"][key+".json"] = digest
        for stage, data, hashes in ((80, control, y["crc_hashes"]), (81, x, y["crc_hashes"]),
                                    (82, y, y["oracle_hashes"]), (83, row, generated)):
            score = dict(direct=dict(data["direct"], **(direct if stage == 80 else signal["direct_hashes"])),
                         generated=dict(data["generated"], **hashes))
            inputs[stage, key] = token(int(data["after_bits"], 16)), data, score
    docs["stage82_paired_summary"] = prev.analyze(oracle, docs, pins82)

    def local(_folder, stage, case, *_):
        return inputs[stage, case["key"]]

    with patch.object(export.old, "frame", return_value=(token(0), token(1), token(255).astype(bool),
                                                         token(15).astype(bool))), \
            patch.object(export.old, "local_case", side_effect=local), patch.object(export, "supplied", side_effect=local):
        doc = export.extract(Path("."), docs, pins)
    return doc, docs, pins


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = fixture()
        cls.result = v.analyze(*cls.panel)

    def test_full_panel(self):
        self.assertEqual(self.result["verified_score_receipts"], 1200)
        self.assertEqual(self.result["matched_pairs"], 300)
        self.assertEqual(self.result["reported_conditioned_steps"], 300)
        for db in ("6", "8"):
            group = self.result["by_snr"][db]
            self.assertEqual(group["position_counts"]["oracle_cmi"]["newly_correct"], 150)
            self.assertEqual(group["position_counts"]["mask_with"]["newly_correct"], 300)
            self.assertEqual(group["effects"]["interaction"]["residual_ter"]["mean"], -1/256)
            self.assertAlmostEqual(group["effects"]["crc_cmi"]["clip_clipped"]["mean"], 0.)

    def test_paired_interaction(self):
        group = self.result["by_snr"]["6"]
        d = group["effects"]["interaction"]["clip_clipped"]
        samples = np.arange(10)*.012-.063
        np.testing.assert_allclose(d["by_image"], samples)
        draws = np.random.default_rng(7906).integers(0, 10, size=(20000, 10))
        np.testing.assert_allclose(d["ci95"], np.quantile(samples[draws].mean(axis=1), [.025, .975]))
        self.assertAlmostEqual(d["mean"], -.009)
        self.assertAlmostEqual(self.result["eight_minus_six"]["interaction"]["clip_clipped"]["mean"], -.0025)

    def test_broken_class_label(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"][20]["provided_label"] = 999
        with self.assertRaisesRegex(ValueError, "conditioning"):
            v.analyze(doc, rest, pins)

    def test_missing_conditioned_step(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"][0]["conditioned_steps"] = 0
        with self.assertRaisesRegex(ValueError, "conditioning"):
            v.analyze(doc, rest, pins)

    def test_unpaired_direct(self):
        grid = {arm: np.zeros((10, 5, 3, 4)) for arm in (*v.ARMS, v.D)}
        grid[v.D][2, 0, 1, 1] = 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            v.estimate(grid, None)

    def test_conflicting_equalities(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            v.check_edges([(0, 2, 1), (2, 5, 0), (5, 11, 0), (11, 13, 0), (13, 0, 0)])

    def test_untrusted_score(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"][1]["generated"]["clip_clipped"] += .01
        with self.assertRaisesRegex(ValueError, "score receipt"):
            v.analyze(doc, rest, pins)

    def test_bad_control(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["signals"][doc["rows"][0]["key"].split("_seed")[0]]["received_hashes"]["pixel_sha256"] = hexmap(0)
        with self.assertRaisesRegex(ValueError, "different pixels"):
            v.analyze(doc, rest, pins)

    def test_changed_historical_maps(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"][0]["changed_vs_crc_with_bits"] = hexmap(0)
        with self.assertRaisesRegex(ValueError, "historical contrast"):
            v.analyze(doc, rest, pins)

    def test_missing_row(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete panel"):
            v.analyze(doc, rest, pins)

    def test_no_extra_fields(self):
        doc, rest, pins = deepcopy(self.panel)
        doc["rows"][0]["ids"] = []
        with self.assertRaisesRegex(ValueError, "row fields"):
            v.analyze(doc, rest, pins)

    def test_chart_marks_and_labels(self):
        chart = ET.fromstring(plot.draw(dict(self.result, public_rows_sha256=hexmap(1))))
        self.assertEqual(len(chart.findall("{*}circle")), 32)
        labels = [node.text for node in chart.findall("{*}text")]
        self.assertEqual(labels.count("差中差"), 4)
        self.assertEqual(labels.count("直接解码"), 2)
        self.assertEqual(labels.count("6 dB"), 3)
        self.assertEqual(labels.count("8 dB"), 3)
        self.assertTrue(any("−0.00900 " in text for text in labels))
        self.assertTrue(any("−0.391 " in text for text in labels))

    def test_reject_incomplete_chart(self):
        with self.assertRaisesRegex(ValueError, "stage83 panel"):
            plot.draw(dict(self.result, complete=False))


if __name__ == "__main__":
    unittest.main()
