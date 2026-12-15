"""Exercise follow-up scoring on in-memory token arrays, without models or file writes."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

import score_stage81_vote_block as v


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.grids = {"absent": {}, "supplied": {}}
        self.histories, self.cases = {}, []
        for snr, i in product(v.SNRS, range(10)):
            name = v.stem(snr, i, 2)
            tx = np.zeros(256, dtype="<i4")
            rx = tx.copy()
            rx[0] = 10
            mask = np.arange(256) < 3
            self.histories[name] = dict(tx=tx, rx=rx, mask=mask, image_index=i, source_sha256="0"*64)
            for seed in v.SEEDS:
                key = f"{name}_seed{seed}"
                self.cases.append(dict(key=key, seed=seed, snr_db=snr, image_index=i, trial=2,
                                       image_sha256="0"*64, stem=name))
                self.grids["absent"][key] = tx.copy()
                self.grids["supplied"][key] = rx.copy()
                self.grids["supplied"][key][1] = 7
                self.grids["supplied"][key][2] = seed % 3

    def panel(self):
        return list(v.build(2, self.histories, self.grids))

    def test_paths_are_trial_specific(self):
        targets = set()
        for trial in (2, 3, 4):
            loc = v.paths(trial)
            self.assertEqual(loc.target.name, f"stage81_trial{trial}_unanimous_scores.json")
            targets.update([loc.score_lock, loc.score_cache, loc.target])
        self.assertEqual(len(targets), 9)

    def test_ineligible_trials_never_read_data(self):
        with patch.object(v.s, "prepare") as prepare:
            for t in (0, 1, 5, -1, 2.0, True):
                with self.assertRaisesRegex(ValueError, "follow-up trial"):
                    v.run(t)
            prepare.assert_not_called()

    def test_complete_arms_preserve_original_rule(self):
        with patch.object(v.receiver, "select", wraps=v.receiver.select) as select:
            output = self.panel()
        self.assertEqual(select.call_count, 40)
        self.assertEqual(len(output), 40)
        self.assertEqual({(row["snr_db"], row["image_index"], row["arm"]) for row, _, _ in output},
                         set(product(v.SNRS, range(10), self.grids)))
        for row, h, ids in output:
            counts = tuple(row[k] for k in ("accepted", "before", "after", "repaired", "spoiled"))
            if row["arm"] == "absent":
                self.assertEqual(counts, (3, 1, 0, 1, 0))
            else:
                self.assertEqual(counts, (2, 1, 2, 0, 1))
                self.assertEqual(ids[:3].tolist(), [10, 7, 0])
            self.assertEqual(h["rx"][:3].tolist(), [10, 0, 0])

    def test_sender_truth_changes_audit_not_selection(self):
        old = self.panel()
        for h in self.histories.values():
            h["tx"][:] = 42
        for (a, _, x), (b, _, y) in zip(old, self.panel(), strict=True):
            np.testing.assert_array_equal(x, y)
            self.assertNotEqual(a["before"], b["before"])
            self.assertEqual(a["accepted"], b["accepted"])

    def test_incomplete_or_duplicate_candidates(self):
        for subset in (self.cases[1:], self.cases[:-1] + self.cases[:1]):
            with self.assertRaisesRegex(ValueError, "duplicated"):
                v.candidates(2, subset, self.histories, {})

    def test_wrong_trial_receipts(self):
        with self.assertRaisesRegex(ValueError, "audit key coverage"):
            v.candidates(2, self.cases, self.histories, {"case_sha256": {"other": "0"*64}})

    def test_unmasked_candidate_edit(self):
        self.grids["supplied"][self.cases[-1]["key"]][-1] = 99
        with self.assertRaisesRegex(ValueError, "unmasked"):
            self.panel()

    def test_incomplete_panel_never_starts_scorer(self):
        with patch.object(v.s, "Scorer") as scorer:
            with self.assertRaisesRegex(ValueError, "incomplete vote"):
                v.score(self.panel()[:-1], v.paths(2), {}, {}, False)
            scorer.assert_not_called()

    def test_lock_changes_are_rejected_even_if_json_equivalent(self):
        config = dict(rule="unanimous", trials=[2])
        with patch.object(Path, "read_bytes", return_value=json.dumps(config).encode()):
            with self.assertRaisesRegex(ValueError, "changed unanimous lock"):
                v.check_lock(v.paths(2), config)

    def test_check_inputs_does_not_score(self):
        with patch.object(v.s, "verified", return_value=b"{}"), patch.object(v, "config"), \
             patch.object(v.s, "prepare", return_value=([], self.histories, {}, {})), \
             patch.object(v.s, "load", return_value={}), patch.object(v.s, "sha", return_value=v.PLAN), \
             patch.object(v, "candidates", return_value=self.grids), patch.object(v, "score") as score, \
             patch.object(Path, "exists", return_value=False), patch.object(v.s, "save") as save, \
             redirect_stdout(StringIO()):
            v.run(2, check_inputs=True)
            score.assert_not_called()
            save.assert_not_called()

    def test_verify_only_rejects_mismatched_rows_without_writing(self):
        settings = dict(trials=[2], token_audit_sha256="a"*64)
        loc = v.paths(2)
        def mock_get(history, ids):
            return dict.fromkeys(v.SCORE_FIELDS, 0) | {"ids_sha256": v.s.ids_hash(ids),
                                                        "source_sha256": history["source_sha256"]}
        with patch.object(v, "check_lock"), patch.object(v, "config", return_value=settings), \
             patch.object(v.s, "sha", side_effect=[settings["token_audit_sha256"], v.SCORE_LOCK]), \
             patch.object(v.s, "load", return_value={}), patch.object(v.s, "Scorer") as mock, \
             patch.object(v.s, "save") as save, patch.object(Path, "mkdir") as mkdir, redirect_stdout(StringIO()):
            mock.return_value.get.side_effect = mock_get
            with self.assertRaisesRegex(ValueError, "changed vote scores"):
                v.score(self.panel(), loc, settings, {}, True)
            mock.assert_called_once_with(loc, {}, True)
            self.assertEqual(mock.return_value.get.call_count, 40)
            save.assert_not_called()
            mkdir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
