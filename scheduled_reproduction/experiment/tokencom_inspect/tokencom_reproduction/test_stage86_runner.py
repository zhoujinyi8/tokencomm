"""Synthetic, CPU-light tests for the Stage 86 runner. No model or image assets."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run_stage86_multiseed as r


TOKENS = (np.arange(256)[None, :] + np.arange(40)[:, None]).astype("<i4")
IMAGES = [dict(image_index=i, label=i%10, imagenet_id=r.base.LABELS[i%10], source_index=i,
               image_sha256=f"file{i}", pixel_sha256=f"pixels{i}", ids_sha256=r.id_hash(tx))
          for i, tx in enumerate(TOKENS)]
LINKS = [dict(image_index=i, snr_db=s, trial=t, stem=f"im{i:02d}_db{s}_t{t}",
              image_sha256=f"file{i}", phy_sha256=f"phy{i}_{s}_{t}")
         for t, i, s in product(r.TRIALS, range(40), r.SNRS)]


def synthetic(c):
    tx = TOKENS[c["image_index"]]
    rx = tx.copy()
    mask = np.arange(256) < 4
    if c["image_index"] == 0 and c["snr_db"] == 8:
        mask[:] = False
    else:
        rx[0] += 1
    if c["stem"] == "im32_db6_t2":
        rx[[19, 23]] += 1
    return SimpleNamespace(tx=tx, rx=rx, mask=mask)


def cases(links=LINKS):
    with patch.object(r, "frame", synthetic):
        return r.make_cases(IMAGES, TOKENS, links)


PLAN = dict(cases=cases(), runner_sha256="source", images_sha256="images", phy_manifest_sha256=r.PHY85)


class GridTests(unittest.TestCase):
    def test_probes_and_order(self):
        self.assertEqual(len({c["key"] for c in PLAN["cases"]}), 1920)
        self.assertEqual(cases(reversed(LINKS)), PLAN["cases"])
        self.assertEqual([c["key"] for c in PLAN["cases"] if c["probe_999"]],
                         [f"{stem}_t{t}_seed20261124_c0" for t in r.TRIALS for stem in ("im00_db6", "im01_db8")])
        for n, shard in product(r.TRIALS, range(3)):
            block = r.selected(PLAN, n, shard)
            self.assertEqual(len(block), 160*n)
            self.assertEqual({c["seed"] for c in block}, {r.SEEDS[shard]})
            self.assertEqual([(c["trial"], c["image_index"], c["snr_db"], c["class_mode"]) for c in block],
                             list(product(range(1, n+1), range(40), (6, 8), (0, 1))))

    def test_bad_limits_and_reordered_trials(self):
        for n, shard in ((0, 0), (5, 0), (True, 0), (4, -1), (1, 3), (2, False)):
            with self.assertRaises(ValueError):
                r.selected(PLAN, n, shard)
        with self.assertRaisesRegex(ValueError, "order"):
            r.selected(dict(cases=PLAN["cases"][::-1]), 4)

    def test_missing_duplicate_wrong_image(self):
        for links in (LINKS[1:], LINKS+[LINKS[0]], [dict(LINKS[0], image_sha256="bad")]+LINKS[1:]):
            with self.assertRaises(ValueError):
                cases(links)

    def test_every_trial_and_snr_needs_a_probe(self):
        def empty(c):
            h = synthetic(c)
            if c["trial"] == 3 and c["snr_db"] == 6:
                h.mask[:] = False
            return h
        with patch.object(r, "frame", empty), self.assertRaisesRegex(ValueError, "probe"):
            r.make_cases(IMAGES, TOKENS, LINKS)

    def test_cli_prefix(self):
        with patch.object(r, "verify") as verify, patch.object(r, "run") as run:
            r.main(["--verify-only", "--through-trial", "2"])
            verify.assert_called_once_with(2)
            r.main(["--shard", "0", "--through-trial", "1"])
            run.assert_called_once_with(0, 1, None, None)
            r.main(["--shard", "2"])
            run.assert_called_with(2, 4, None, None)
            r.main(["--shard", "1", "--max-new", "10", "--seconds", "240"])
            run.assert_called_with(1, 4, 10, 240)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            r.main(["--check-inputs", "--through-trial", "2"])

    def test_limits(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            r.main(["--check-inputs","--seconds","2"])
        for kw in (dict(seconds=-1),dict(max_new=0)):
            with self.assertRaisesRegex(ValueError, "positive"):
                r.run(0, **kw)

    def test_invalid_frame_identity(self):
        for update in (dict(trial=0), dict(trial=True), dict(trial=4), dict(stem="im00_db6")):
            with self.assertRaisesRegex(ValueError, "coordinate"):
                r.frame(dict(LINKS[0], **update))


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for key, name in (("INPUTS", ""), ("OUT", ""), ("PLAN", "plan.json"), ("AUDIT", "audit.json")):
            ctx = patch.object(r, key, self.folder / name)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.c = next(c for c in PLAN["cases"] if c["stem"] == "im32_db6_t2")
        self.h = synthetic(self.c)

    def test_physical_file_and_crc_misses(self):
        h = self.h
        archive = self.folder / (self.c["stem"] + ".npz")
        oracle = h.mask.copy()
        oracle[16:24] = True
        np.savez(archive, transmitted=h.tx, received=h.rx, crc_token_mask=h.mask, oracle_token_mask=oracle)
        def bits(a):
            return np.packbits(a, bitorder="big").tobytes().hex()
        row = dict(self.c, phy_sha256=r.sha(archive), tx_sha256=r.id_hash(h.tx), rx_sha256=r.id_hash(h.rx),
                   before=3, crc_masked=4, oracle_masked=12, crc_missed=2, before_bits=bits(h.tx != h.rx),
                   crc_bits=bits(h.mask), oracle_bits=bits(oracle))
        np.testing.assert_array_equal(r.frame(row).mask, h.mask)
        for update in (dict(crc_missed=0), dict(crc_bits=bits(oracle)), dict(before=1),
                       dict(phy_sha256="bad"), dict(rx_sha256=row["tx_sha256"])):
            with self.assertRaises(ValueError):
                r.frame(dict(row, **update))

    def test_complete_receipt_and_metadata(self):
        path = self.folder / (self.c["key"] + ".json")
        ids = self.h.rx.copy()
        ids[0] = self.h.tx[0]
        archive = path.with_suffix(".npz")
        pin = r.store_ids(archive, ids)
        row = r.checked_record(self.c, "pin", self.h, ids, 3, None, pin, 1, 1.0)
        self.assertEqual((row["before"], row["after"], row["unmasked_errors"]), (3, 2, 2))
        r.save(path, row)
        self.assertEqual(r.verified_case(path, self.c, "pin", self.h), (row, r.sha(path)))
        for update in (dict(steps=4), dict(trial=1), dict(unmasked_errors=0), dict(worker_pid=0),
                       dict(elapsed_seconds=-1.), dict(class_mode=False), dict(torch_version=None),
                       dict(added_field="extra"), dict(array_sha256="bad")):
            path.write_bytes(r.encoded(dict(row, **update)))
            with self.assertRaises(ValueError):
                r.verified_case(path, self.c, "pin", self.h)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            r.checked_record(self.c, "pin", self.h, self.h.tx.copy(), 3, None, pin, 1, 1.0)
        with self.assertRaisesRegex(ValueError, "orphan"):
            r.store_ids(archive, self.h.tx)

    def test_resume_without_model_or_repeat(self):
        first = r.selected(PLAN, 1, 0)[:4]  # Two nonempty frames, then two empty masks.
        r.PLAN.write_bytes(b"fixture")
        pin = r.sha(r.PLAN)
        calls = []
        def fake_generate(gen, c, rx, mask):
            truth = synthetic(c)
            np.testing.assert_array_equal(rx, truth.rx)
            np.testing.assert_array_equal(mask, truth.mask)
            calls.append(c["key"])
            return rx.copy(), r.schedule.steps(int(mask.sum())), True if c["probe_999"] else None
        fake = SimpleNamespace(torch=SimpleNamespace(__version__=r.TORCH_VERSION))
        with patch.object(r, "read_plan", return_value=(PLAN, pin)), patch.object(r, "selected", return_value=first), \
                patch.object(r, "frame", synthetic), patch.object(r, "generate", fake_generate), \
                patch.object(r.base.prior, "Generator", return_value=fake) as model, redirect_stdout(StringIO()):
            # An interrupted save left only the first array. Restart must compare it.
            r.store_ids(r.OUT / (first[0]["key"] + ".npz"), synthetic(first[0]).rx)
            r.run(0, 1)
            r.run(0, 1)
            self.assertEqual(calls, [c["key"] for c in first])
            model.assert_called_once()
            last = r.OUT / (first[-1]["key"] + ".json")
            row = json.loads(last.read_bytes())
            self.assertEqual((row["steps"], row["torch_version"], row["origin"]), (0, None, "empty_crc_passthrough"))
            last.write_bytes(r.encoded(dict(row, plan_sha256="different")))
            with self.assertRaisesRegex(ValueError, "receipt"):
                r.run(0, 1)
            self.assertFalse(r.AUDIT.exists())

    def test_reject_pinned_source_drift(self):
        r.PLAN.write_bytes(r.encoded(dict(created_utc="fixture")))
        initial = r.sha(r.PLAN)
        self.assertEqual(r.pinned(r.PLAN, initial), {"created_utc": "fixture"})
        r.PLAN.write_bytes(r.PLAN.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            r.pinned(r.PLAN, initial)
        with patch.object(r, "expected_plan", return_value={"created_utc":"fixture"}), \
                self.assertRaisesRegex(ValueError, "plan"):
            r.read_plan()

    def test_early_verification_rejects_partial_shard(self):
        with patch.object(r, "read_plan", return_value=(PLAN, "pin")), self.assertRaisesRegex(ValueError, "incomplete"):
            r.verify(1)
        self.assertFalse(r.AUDIT.exists())

    def audit(self, n, available):
        def fake_verified(path, c, pin, h):
            steps = r.schedule.steps(int(h.mask.sum()))
            row = r.checked_record(c, pin, h, h.rx, steps, True if c["probe_999"] else None, "a"*64, 1, 1.)
            return row, r.digest(r.encoded(row))
        hashes = {r.PLAN: "pin", r.ANALYSIS: r.ANALYSIS_PIN, r.PHY: r.PHY85}
        original = r.sha
        def hash_file(path):
            return hashes[path] if path in hashes else original(path)
        simulated = [SimpleNamespace(stem=c["key"]) for c in PLAN["cases"][:available]]
        with patch.object(r, "read_plan", return_value=(PLAN, "pin")), patch.object(r, "frame", synthetic), \
                patch.object(r, "verified_case", fake_verified), patch.object(r, "sha", hash_file), \
                patch.object(Path, "glob", return_value=simulated), redirect_stdout(StringIO()):
            return r.verify(n)

    def test_trial_prefix_read_only_and_next_trial_in_progress(self):
        out = self.audit(1, 511)
        self.assertFalse(out["complete"])
        self.assertEqual((out["completed_cases"], out["probe_999_exact"], out["crc_missed_input_ids"]), (480, 2, 0))
        self.assertFalse(r.AUDIT.exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.audit(2, 959)
        self.assertFalse(r.AUDIT.exists())

    def test_full_audit_includes_extra_probe_cost_and_misses(self):
        out = self.audit(4, 1920)
        self.assertEqual(json.loads(r.AUDIT.read_bytes()), out)
        self.assertTrue(out["complete"])
        self.assertEqual((out["completed_cases"], out["physical_receptions"], out["paired_coordinates"]),
                         (1920, 320, 960))
        self.assertEqual((out["probe_999_exact"], out["probe_steps"], out["unmasked_edits"]), (8, 24, 0))
        self.assertEqual((out["crc_missed_input_ids"], out["retained_unmasked_errors"]), (2, 12))
        self.assertEqual((out["empty_crc_passthrough"], out["decoding_calls"], out["transformer_calls"]),
                         (24, 1904, 5712))


if __name__ == "__main__":
    unittest.main()
