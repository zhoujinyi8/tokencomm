"""Read-only protocol tests. No model, channel files or on-disk plans needed."""
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run_stage82_multiseed as r


class Array:
    """The four CPU tensor operations the runner uses at its generator boundary."""
    def __init__(self, values):
        self.data = np.array(values)

    def long(self):
        return Array(self.data.astype("int64"))

    def bool(self):
        return Array(self.data.astype(bool))

    def reshape(self, *shape):
        return Array(self.data.reshape(*shape))

    def reshape_as(self, other):
        return self.reshape(*other.data.shape)

    def numpy(self):
        return self.data


class FakeGenerator:
    def __init__(self):
        self.torch = SimpleNamespace(from_numpy=Array, equal=lambda a, b: np.array_equal(a.data, b.data))
        self.calls = []
        self.break_probe = False

    def generate(self, rx, tx, mask, seed, label, mode):
        self.calls.append((seed, label, mode, mask.data.copy()))
        y = rx.numpy().copy()
        if label == 999 and self.break_probe:
            y[0, 0, 0] += 1
        return Array(y), 5


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for t, i, seed, snr in product((1, 0, 2, 3, 4), range(10), r.SEEDS, [6, 8]):
            name = r.stem(snr, i, t)
            cls.cases.append(dict(stem=name, key=f"{name}_seed{seed}", snr_db=snr,
                                  trial=t, image_index=i, seed=seed))

    def setUp(self):
        self.first = self.cases[0]
        self.other = self.cases[2]
        tx = np.zeros(256, dtype="<i4")
        rx = tx.copy()
        rx[0] = 7
        self.h = SimpleNamespace(tx=tx, rx=rx, mask=np.arange(256) < 4, reference=rx.copy(), steps=5)

    def result(self):
        return r.receipt(self.first, "plan", 0, self.h, self.h.reference, 5, True)

    def test_prefix_and_shards_partition_the_original_order(self):
        for n in range(1, 6):
            groups = [r.shard_cases(self.cases, j, n) for j in range(3)]
            self.assertEqual(len({c["key"] for group in groups for c in group}), n*60)
            for j, group in enumerate(groups):
                self.assertEqual(group, [c for c in self.cases[:n*60] if c["seed"] == r.SEEDS[j]])
                self.assertEqual(len(group), n*20)

    def test_invalid_limit_or_shard(self):
        for shard, cap in [(-1, 1), (3, 1), (0, 0), (0, 6), (False, 1), (0, True)]:
            with self.assertRaises(ValueError):
                r.shard_cases(self.cases, shard, cap)

    def test_reordered_or_incomplete_grid(self):
        for grid in (self.cases[:-1], self.cases[1:] + [self.first], self.cases[:1]*300):
            with self.assertRaisesRegex(ValueError, "grid"):
                r.check_grid(grid)

    def test_only_two_placeholder_probes(self):
        probes = [c for c in self.cases if r.probe_case(c)]
        self.assertEqual(probes, self.cases[:2])
        self.assertEqual([c["snr_db"] for c in probes], [6, 8])

    def test_generator_sees_only_placeholders_in_unconditional_mode(self):
        gen = FakeGenerator()
        ids, n, probe = r.generate(gen, self.first, self.h)
        np.testing.assert_array_equal(ids, self.h.rx)
        self.assertEqual(ids.dtype, np.dtype("<i4"))
        self.assertEqual((n, probe), (5, True))
        self.assertEqual([call[:3] for call in gen.calls], [(20261124, 0, 0), (20261124, 999, 0)])
        for call in gen.calls:
            np.testing.assert_array_equal(call[3].reshape(-1), self.h.mask)
        self.assertIsNone(r.generate(gen, self.other, self.h)[2])
        self.assertEqual(gen.calls[-1][:3], (20261125, 0, 0))

    def test_probe_mismatch(self):
        gen = FakeGenerator()
        gen.break_probe = True
        with self.assertRaisesRegex(ValueError, "dummy-label"):
            r.generate(gen, self.first, self.h)

    def test_token_counts_do_not_confuse_ter_af_and_residual_ter(self):
        rec = self.result()
        self.assertEqual((rec["before"], rec["after"], rec["masked_correct"], rec["ter_af"]), (1, 1, 3, 3/256))
        self.assertEqual(rec["changed_vs_historical"], 0)
        self.assertEqual(rec["steps"], rec["dropped_steps"])
        self.assertEqual(rec["dummy_label"], 0)
        self.assertEqual(rec["origin"], "fresh")
        ids = self.h.tx.copy()
        ids[2] = 4
        row = r.receipt(self.other, "plan", 1, self.h, ids, 3, None)
        self.assertEqual((row["repaired"], row["spoiled"], row["changed_vs_historical"]), (1, 1, 2))

    def test_first_seed_must_match_archived_ids_and_steps(self):
        for ids, steps in [(self.h.tx, 5), (self.h.rx, 4)]:
            with self.assertRaisesRegex(ValueError, "stage62"):
                r.receipt(self.first, "plan", 0, self.h, ids, steps, True)

    def test_disallow_wrong_probe_or_unmasked_change(self):
        with self.assertRaisesRegex(ValueError, "placeholder"):
            r.receipt(self.first, "plan", 0, self.h, self.h.rx, 5, None)
        ids = self.h.rx.copy()
        ids[-1] += 1
        with self.assertRaisesRegex(ValueError, "unmasked"):
            r.receipt(self.other, "plan", 1, self.h, ids, 5, None)

    def test_scorer_accepts_runner_receipt(self):
        buf = BytesIO()
        np.savez_compressed(buf, ids=self.h.rx)
        raw = buf.getvalue()
        row = dict(self.result(), array_sha256=r.scoring.digest(raw))
        encoded = json.dumps(row).encode()
        loc = SimpleNamespace(cases=Path("none"), stage=82)
        identity = dict(plan_sha256="plan", class_mode=0, stage62_seed=20261124)
        history = dict(rx=self.h.rx, mask=self.h.mask, historical=self.h.reference)
        with patch.object(Path, "read_bytes", lambda p: raw if p.suffix == ".npz" else encoded):
            ids, h = r.scoring.read_generated(loc, self.first, identity, history)
            self.assertEqual(h, r.scoring.digest(encoded))
            np.testing.assert_array_equal(ids, self.h.rx)

    def test_resume_recounts_and_rejects_bad_receipt(self):
        row = dict(self.result(), array_sha256="digest")
        path = Path("case.json")
        with patch.object(Path, "exists", return_value=True), \
             patch.object(r.scoring, "load", return_value=row), \
             patch.object(r.scoring, "arrays", return_value={"ids": self.h.rx}) as arrays:
            self.assertTrue(r.completed(path, self.first, "plan", 0, self.h))
            arrays.assert_called_with(path.with_suffix(".npz"), "digest")
            for k in ["plan_sha256", "ids_sha256", "dropped_steps", "dummy_label", "shard", "after"]:
                original, row[k] = row[k], "wrong"
                with self.assertRaisesRegex(ValueError, "invalid saved case"):
                    r.completed(path, self.first, "plan", 0, self.h)
                row[k] = original

    def test_completed_shard_never_imports_the_model(self):
        base = dict(cases=self.cases)
        plan = r.expected_plan(base, "fixed")
        with patch.object(r, "parent", return_value=base), \
             patch.object(Path, "read_bytes", return_value=json.dumps(plan).encode()), \
             patch.object(Path, "is_dir", return_value=True), \
             patch.object(r, "frame", return_value=self.h), \
             patch.object(r, "completed", return_value=True) as complete, \
             patch.object(r.prior, "Generator") as generator, patch("builtins.print"):
            r.run(0, 1)
            self.assertEqual(complete.call_count, 20)
            generator.assert_not_called()

    def test_only_the_original_oracle_mask_enters_frame(self):
        c = dict(self.first, image_sha256="img", reference_sha256="rec", reference_ids_sha256="npz",
                 phy_sha256="phy")
        src = dict(transmitted=self.h.tx, received=self.h.rx, source_image_sha256=np.asarray("img"),
                   oracle_token_mask=self.h.mask, crc_token_mask=np.ones(256, dtype=bool),
                   **{k: np.asarray(c[k]) for k in ("snr_db", "image_index", "trial")})
        archived = dict(c, source_sha256="img", latent_sha256="npz", source_phy_sha256="phy",
                        masked_tokens={"oracle": 4}, rows=[dict(path=r.ARM, correct_tokens=255,
                                                                 whole_image_ter=1/256, steps=5)])
        buffer = BytesIO()
        np.savez_compressed(buffer, direct=self.h.rx, ideal_correct_tokens=self.h.tx,
                            oracle_without_cmi=self.h.reference)
        with patch.object(r.scoring, "arrays", return_value=src), \
             patch.object(r.scoring, "load", return_value=archived), \
             patch.object(r.scoring, "verified", return_value=buffer.getvalue()):
            np.testing.assert_array_equal(r.frame(c).mask, self.h.mask)
            src["oracle_token_mask"] = np.roll(self.h.mask, 4)
            with self.assertRaisesRegex(ValueError, "mask coverage"):
                r.frame(c)


if __name__ == "__main__":
    unittest.main()
