"""In-memory stage83 checks, no trained networks or local evidence required."""
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import run_stage83_multiseed as r
import score_stage83 as score


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = []
        for t, i, z, s in product((1, 0, 2, 3, 4), range(10), r.SEEDS, (6, 8)):
            stem = r.control.stem(s, i, t)
            cls.grid.append(dict(key=f"{stem}_seed{z}", stem=stem, trial=t, seed=z, snr_db=s,
                                 image_index=i, image_sha256=f"digest{i}"))
        cls.metadata = [dict(class_name=f"c{i}", image_sha256=f"digest{i}", label=i) for i in range(10)]
        cls.lookup = {f"c{i}": v for i, v in enumerate(r.LABELS)}

    def setUp(self):
        tx = np.zeros(256, dtype="<i4")
        rx = tx.copy()
        rx[1] = 2
        self.h = SimpleNamespace(tx=tx, rx=rx, reference=tx.copy(), steps=4, mask=np.arange(256)<4)
        self.first = self.grid[6]
        self.other = self.grid[8]
        self.base = dict(stage=82, path="oracle_without_cmi", stage80_plan_sha256=r.control.BASE_SHA, cases=self.grid,
                         class_mode=0, seeds=list(r.SEEDS), images=10, trials=list(range(5)), snr_db=[6, 8],
                         generation_parameters={}, source_sha256={}, weights={}, author_source_sha256={},
                         expected_cases=300, threads=4, mask_field="oracle_token_mask")
        self.plan = r.expected_plan(self.base, "fixed")

    def test_stage81_scorer_recognizes_supplied_oracle(self):
        self.assertEqual(r.scoring.check_plan(self.plan, self.base, 83), "oracle_with_cmi")
        self.assertIsNone(self.plan["dummy_label"])
        self.assertEqual(self.plan["class_mode"], 1)
        self.assertEqual(self.plan["mask_field"], "oracle_token_mask")
        self.assertEqual(self.plan["probe_count"], 0)

    def test_local_label_is_not_the_imagenet_id(self):
        labels = r.labels_for(self.metadata, self.lookup, self.grid)
        self.assertEqual(labels, [0, 217, 482, 491, 497, 566, 569, 571, 574, 701])
        self.assertNotEqual(self.metadata[1]["label"], labels[1])

    def test_changed_class_or_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "class mapping"):
            r.labels_for(self.metadata, dict(self.lookup, c1=1), self.grid)
        bad_grid = [dict(self.first, image_sha256="other")]
        with self.assertRaisesRegex(ValueError, "image / class"):
            r.labels_for(self.metadata, self.lookup, bad_grid)

    def test_generated_calls_require_class_even_for_label_zero(self):
        for case, label in ((self.grid[0], 0), (self.first, 217)):
            gen = MagicMock()
            gen.mode, gen.label, gen.calls = 1, label, 4
            output = MagicMock()
            output.numpy.return_value = self.h.tx.reshape(1, 16, 16)
            gen.generate.return_value = (output, 4)
            ids, n = r.generate(gen, case, self.h)
            self.assertEqual(n, 4)
            self.assertEqual(gen.generate.call_count, 1)
            self.assertEqual(gen.generate.call_args.args[-3:], (case["seed"], label, 1))
            np.testing.assert_array_equal(ids, self.h.tx)

    def test_nonconditioned_or_wrong_label_is_rejected(self):
        for mode, label, steps in ((0, 217, 4), (1, 0, 4), (1, 217, 3)):
            gen = MagicMock()
            gen.mode, gen.label, gen.calls = mode, label, steps
            gen.generate.return_value = (MagicMock(), 4)
            with self.assertRaisesRegex(ValueError, "class conditions"):
                r.generate(gen, self.first, self.h)

    def test_reference_is_supplied_oracle_not_prior_arm(self):
        c = dict(self.first, reference_ids_sha256="ids", reference_sha256="receipt")
        archive = BytesIO()
        np.savez_compressed(archive, oracle_with_cmi=self.h.tx, oracle_without_cmi=self.h.rx)
        old = SimpleNamespace(**vars(self.h))
        old.reference = self.h.rx
        receipt = dict(rows=[dict(path="oracle_with_cmi", steps=7, correct_tokens=256, whole_image_ter=0.)])
        with patch.object(r.control, "frame", return_value=old), \
             patch.object(r.scoring, "verified", return_value=archive.getvalue()), \
             patch.object(r.scoring, "load", return_value=receipt):
            new = r.frame(c)
            self.assertIs(old.mask, new.mask)
            self.assertEqual(new.steps, 7)
            np.testing.assert_array_equal(new.reference, self.h.tx)

    def test_conditional_receipt_fields(self):
        record = r.receipt(self.first, "pin", 0, self.h, self.h.tx, 4)
        self.assertEqual(record["conditioned_steps"], record["steps"])
        self.assertEqual(record["provided_label"], 217)
        self.assertEqual(record["dropped_steps"], 0)
        self.assertIsNone(record["probe_999_exact"])
        self.assertIsNone(record["dummy_label"])
        self.assertEqual(record["changed_vs_historical"], 0)
        self.assertEqual(record["repaired"], 1)
        self.assertEqual(record["ter_af"], 4/256)
        self.assertEqual(record["after"], 0)

    def test_control_seed_requires_exact_ids_and_steps(self):
        for ids, steps in [(self.h.tx, 3), (self.h.rx, 4)]:
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                r.receipt(self.first, "pin", 0, self.h, ids, steps)
        row = r.receipt(self.other, "pin", 1, self.h, self.h.rx, 5)
        self.assertEqual(row["changed_vs_historical"], 1)

    def test_reject_unmasked_edit(self):
        bad = self.h.tx.copy()
        bad[100] = 1
        with self.assertRaisesRegex(ValueError, "unmasked edit"):
            r.receipt(self.other, "pin", 1, self.h, bad, 4)

    def test_resume_recounts_and_checks_conditioned_steps(self):
        row = dict(r.receipt(self.first, "plan", 0, self.h, self.h.tx, 4), array_sha256="arr")
        with patch.object(Path, "exists", return_value=True), patch.object(r.scoring, "load", return_value=row), \
             patch.object(r.scoring, "arrays", return_value={"ids": self.h.tx}):
            path = Path("case.json")
            self.assertTrue(r.completed(path, self.first, "plan", 0, self.h))
            for k, change in (("provided_label", 1), ("dropped_steps", 4), ("conditioned_steps", 3),
                              ("dummy_label", 0), ("probe_999_exact", True), ("plan_sha256", "other")):
                old, row[k] = row[k], change
                with self.assertRaisesRegex(ValueError, "invalid saved case"):
                    r.completed(path, self.first, "plan", 0, self.h)
                row[k] = old

    def test_resume_prefix_skips_completed_cases_without_model(self):
        with patch.object(r, "read_plan", return_value=(self.plan, "h")), \
             patch.object(r, "frame", return_value=self.h), \
             patch.object(r, "completed", return_value=True) as done, \
             patch.object(r, "Generator") as generator, patch("builtins.print"):
            r.run(2, 2)
            self.assertEqual(done.call_count, 40)
            self.assertEqual({a.args[1]["trial"] for a in done.call_args_list}, {1, 0})
            self.assertTrue(all(a.args[1]["seed"] == 20261126 for a in done.call_args_list))
            generator.assert_not_called()

    def test_scoring_receipt_compatibility(self):
        buf = BytesIO()
        np.savez_compressed(buf, ids=self.h.tx)
        raw = buf.getvalue()
        record = dict(r.receipt(self.first, "pin", 0, self.h, self.h.tx, 4), array_sha256=r.scoring.digest(raw))
        data = json.dumps(record).encode()
        history = dict(mask=self.h.mask, historical=self.h.reference, rx=self.h.rx)
        identity = dict(plan_sha256="pin", class_mode=1, path=r.ARM)
        with patch.object(Path, "read_bytes", lambda p: raw if p.suffix == ".npz" else data):
            ids, h = r.scoring.read_generated(r.scoring.Locations(83), self.first, identity, history)
            self.assertEqual(h, r.scoring.digest(data))
            np.testing.assert_array_equal(ids, self.h.tx)

    def test_scoring_uses_exact_engine_and_stage_number(self):
        with patch.object(score.engine, "sha", side_effect=[score.SCORER, "pin"]), \
             patch.object(r, "read_plan", return_value=(self.plan, "pin")), \
             patch.object(score.engine, "load", return_value=self.base), \
             patch.object(score, "verify_receipts", return_value=60), patch.object(score.engine, "execute") as api:
            score.execute(check_inputs=True)
            api.assert_called_once_with(stage=83, follow=False, verify_only=False, check_inputs=True)

    def test_verification_requires_complete_panel(self):
        with patch.object(score.engine, "sha", return_value=score.SCORER), \
             patch.object(r, "read_plan", return_value=(self.plan, "pin")), \
             patch.object(score.engine, "load", return_value=self.base), \
             patch.object(score, "verify_receipts", return_value=299), patch.object(score.engine, "execute") as api:
            with self.assertRaisesRegex(ValueError, "incomplete class panel"):
                score.execute(verify_only=True)
            api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
