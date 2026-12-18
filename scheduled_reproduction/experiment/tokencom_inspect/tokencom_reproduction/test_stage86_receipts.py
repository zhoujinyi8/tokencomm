"""Self-contained CPU checks of the Stage 86 evidence replay. No model, image or network access."""
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run_stage86_multiseed as runner
import verify_stage86_receipts as v

T = 2


def score(ids):
    return dict(psnr_raw=22., lpips_normalized=0.2, clip_clipped=0.75,
                pixel_sha256=v.sha(b"pixels" + ids.tobytes()))


def sample(whole=False):
    """Exercise both branches of voting, a missed packet and an empty mask."""
    packet = dict(trial=T, images=[], phy={}, cases={}, originals={}, scores={}, controls={},
                  score_lock=dict(stage85_scores_sha256="8"*64))
    doc = dict(frames={}, scores={})
    pins = {}
    for i, s in (product(range(40), v.SNRS) if whole else [(0, 6)]):
        order = v.keys(i, s, T)
        stem = order[1]
        image_sha, phy_sha = v.sha(str(i).encode()), v.sha(stem.encode())
        if i == len(packet["images"]):
            packet["images"].append(dict(image_index=i, image_sha256=image_sha))
        tx = np.arange(256, dtype="<i4") + i
        rx = tx.copy()
        mask = np.arange(256) < 4
        if i == 7 and s == 8:
            mask[:] = False
        else:
            rx[0] += s
        if i == 0 and s == 6:
            rx[[17, 31]] += 2
        h = SimpleNamespace(tx=tx, rx=rx, mask=mask)
        cols = np.repeat(rx.reshape(1, -1), 10, axis=0)
        cols[0] = tx
        if mask.any():
            cols[2:5, 0] = tx[0]
            cols[2:4, 1] += 3
            cols[5:8, 2] += 7
            cols[8, 0] = tx[0]
            cols[9, 2] += 7
        link = dict(before_bits=np.packbits(tx != rx).tobytes().hex(), before=int((tx != rx).sum()),
                    crc_bits=np.packbits(mask).tobytes().hex(), crc_masked=int(mask.sum()),
                    crc_missed=int(((tx != rx) & ~mask).sum()), phy_sha256=phy_sha,
                    tx_sha256=runner.id_hash(tx), rx_sha256=runner.id_hash(rx))
        packet["phy"][stem] = link
        packet["controls"][stem] = dict(image_index=i, ids_sha256=runner.id_hash(rx), score=score(rx))
        generated, hashes = {}, {}
        doc["frames"][stem] = dict(equal=v.first.encode_equal(cols), generated=generated)
        for j, key in enumerate(order):
            ids = cols[j]
            digest, errors = runner.id_hash(ids), int((tx != ids).sum())
            if j < 2:
                packet["scores"][key] = [errors/256, 22., 0.2, 0.75]
                packet["originals"][key] = score(ids)
                continue
            if j < 8:
                mode, k = divmod(j-2, 3)
                probe = i == 0 and j == 2
                case = dict(key=key, stem=stem, image_index=i, snr_db=s, trial=T,
                            image_sha256=image_sha, phy_sha256=phy_sha, seed=v.SEEDS[k], class_mode=mode,
                            imagenet_id=v.gen.LABELS[i%10], probe_999=probe)
                packet["cases"][key] = case
                raw = runner.checked_record(case, v.PLAN, h, ids, v.steps(int(mask.sum())),
                                            True if probe else None, v.sha(b"npz"+ids.tobytes()), 1, 0.25)
                generated[key] = raw
                hashes[key] = v.sha(runner.encoded(raw))
                parents, role = [hashes[key]], "generated"
            else:
                start = 2+3*(j-8)
                parents = [phy_sha]+[hashes[name] for name in order[start:start+3]]
                role = "unanimous"
            item = dict(stage=86, lock_sha256=v.LOCK, key=key, image_index=i, role=role, parents=parents,
                        ids_sha256=digest, errors=errors, source_sha256=image_sha, score=score(ids),
                        score_sha256=v.direct.record_hash(score(ids)))
            doc["scores"][key] = item
            pins[key] = v.direct.record_hash(item)
    summary = dict(stage=86, trial=T, complete=True, lock_sha256=v.LOCK, generated=480, unanimous=160,
                   direct_reference=80, case_sha256=pins)
    return packet, doc, summary


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.packet, self.doc, summary = sample()
        self.pins = summary["case_sha256"]
        self.keys = v.keys(0, 6, T)
        self.frame = self.doc["frames"][self.keys[1]]
        self.generated = self.frame["generated"][self.keys[2]]

    def run_frame(self):
        return v.frame(0, 6, self.packet, self.doc, self.pins)

    def mutate(self, j, path, value):
        key = self.keys[j]
        item = self.doc["scores"][key]
        item[path] = value
        self.pins[key] = v.direct.record_hash(item)

    def test_missed_error_is_counted(self):
        grid, change = self.run_frame()
        self.assertEqual(grid.shape, (10, 4))
        self.assertTrue(all(r["unmasked_errors"] == 2 for r in change))
        self.assertEqual(grid[8, 0], 2/256)
        self.assertEqual(grid[9, 0], 4/256)
        self.assertEqual(change[6]["selected"], 3)
        self.assertEqual(change[6]["changed"], 1)

    def test_generated_reordered_json_keys(self):
        self.frame["generated"][self.keys[2]] = dict(reversed(self.generated.items()))
        self.run_frame()

    def test_bad_trial_key(self):
        self.generated["trial"] = 1
        with self.assertRaisesRegex(ValueError, "generation receipt"):
            self.run_frame()

    def test_missing_receipt(self):
        self.frame["generated"].pop(self.keys[4])
        with self.assertRaisesRegex(ValueError, "generation keys"):
            self.run_frame()

    def test_false_generation_provenance(self):
        for field, bad in (("probe_999_exact", False), ("worker_pid", True), ("dummy_label", 999),
                           ("steps", self.generated["steps"]+1), ("unmasked_errors", 0),
                           ("shard", 1), ("seed", v.SEEDS[2]), ("elapsed_seconds", -1.)):
            with self.subTest(field=field), patch.dict(self.generated, {field: bad}):
                with self.assertRaises(ValueError):
                    self.run_frame()

    def test_changed_worker_metadata_disagrees_with_parent(self):
        self.generated["elapsed_seconds"] = 5.0
        with self.assertRaisesRegex(ValueError, "score receipt"):
            self.run_frame()

    def test_no_oracle_edit_of_crc_miss(self):
        a = v.first.decode_equal(self.frame["equal"]).copy()
        a[2, 17] = a[0, 17]
        self.frame["equal"] = v.first.encode_equal(a)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            self.run_frame()

    def test_two_of_three_is_not_unanimous(self):
        a = v.first.decode_equal(self.frame["equal"]).copy()
        a[8, 1] = a[2, 1]
        self.frame["equal"] = v.first.encode_equal(a)
        with self.assertRaisesRegex(ValueError, "unanimous"):
            self.run_frame()

    def test_vote_parent_order(self):
        parents = self.doc["scores"][self.keys[8]]["parents"]
        self.mutate(8, "parents", [parents[0]] + list(reversed(parents[1:])))
        with self.assertRaisesRegex(ValueError, "score receipt"):
            self.run_frame()

    def test_wrong_vote_id_hash(self):
        self.mutate(8, "ids_sha256", "f"*64)
        with self.assertRaisesRegex(ValueError, "vector equivalence"):
            self.run_frame()

    def test_mismatched_score_on_identical_ids(self):
        updated = dict(self.doc["scores"][self.keys[9]]["score"], psnr_raw=11.0)
        self.mutate(9, "score", updated)
        self.mutate(9, "score_sha256", v.direct.record_hash(updated))
        with self.assertRaisesRegex(ValueError, "repeated ID metrics"):
            self.run_frame()

    def test_reject_metric_corruption(self):
        for k, bad in (("clip_clipped", 1.1), ("lpips_normalized", -0.3),
                       ("psnr_raw", True), ("pixel_sha256", "wrong")):
            with self.subTest(field=k):
                updated = dict(self.doc["scores"][self.keys[3]]["score"], **{k: bad})
                self.mutate(3, "score", updated)
                with self.assertRaises(ValueError):
                    self.run_frame()

    def test_missing_score_anchor(self):
        self.pins[self.keys[3]] = "0"*64
        with self.assertRaisesRegex(ValueError, "score digest"):
            self.run_frame()

    def test_incorrect_metric_digest(self):
        self.mutate(2, "score_sha256", "d"*64)
        with self.assertRaisesRegex(ValueError, "score receipt"):
            self.run_frame()


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet, cls.doc, cls.summary = sample(whole=True)
        score_rows = dict(stage=86, trial=T, scores=cls.doc["scores"])
        public = dict(stage=86, trial=T, plan_sha256=v.PLAN, frames=cls.doc["frames"],
                      score_rows_sha256=v.direct.record_hash(score_rows),
                      score_summary_sha256=v.direct.record_hash(cls.summary))
        cls.files = {f"stage86_t{T}_{k}.json": v.direct.canonical(d)
                     for k, d in (("public_rows", public), ("score_rows", score_rows), ("score_summary", cls.summary))}

    def replay(self, files=None):
        source = self.files if files is None else files
        with patch.object(v, "inputs", return_value=self.packet), \
             patch.object(Path, "read_bytes", lambda p: source[p.name]):
            return v.verify(Path("fixture"), T)

    def test_full_json_replay(self):
        report = self.replay()
        checks = report["checks"]
        self.assertEqual(checks["completed_cases"], 480)
        self.assertEqual(checks["verified_scores"], 640)
        self.assertEqual(checks["probe_999_exact"], 2)
        self.assertEqual(checks["crc_missed_input_ids"], 2)
        self.assertEqual(checks["retained_unmasked_errors"], 12)
        self.assertEqual(checks["retained_vote_errors"], 4)
        self.assertEqual(checks["empty_crc_passthrough"], 6)
        self.assertEqual(checks["decoding_calls"], 476)
        self.assertEqual(checks["probe_steps"], 2*v.steps(4))
        self.assertEqual(checks["transformer_calls"], 476*v.steps(4))
        self.assertEqual(checks["reported_dropped_steps"], 237*v.steps(4))
        for s in (6, 8):
            self.assertEqual(report["grids"][s].shape, (40, 10, 4))
            self.assertEqual(len(report["changes"][s]), 40)
            self.assertEqual(len(report["changes"][s][0]), 8)
        self.assertEqual(len(report["document"]["scores"]), 640)
        self.assertEqual(report["digests"]["plan"], v.PLAN)

    def test_summary_mutation(self):
        for bad in (dict(generated=479), dict(unanimous=159), dict(complete=1), dict(trial=3),
                    dict(lock_sha256="0"*64), dict(case_sha256={})):
            with self.subTest(change=bad), self.assertRaisesRegex(ValueError, "score manifest"):
                v.analyze(self.packet, self.doc, dict(self.summary, **bad))

    def test_missing_frame_or_score(self):
        for section in ("frames", "scores"):
            rows = dict(self.doc[section])
            rows.popitem()
            with self.assertRaisesRegex(ValueError, "coverage"):
                v.analyze(self.packet, dict(self.doc, **{section: rows}), self.summary)

    def test_reject_interchanged_score_file(self):
        name = f"stage86_t{T}_score_rows.json"
        with self.assertRaisesRegex(ValueError, "public row metadata"):
            self.replay(dict(self.files, **{name: self.files[name] + b"\n"}))

    def test_duplicate_json_key(self):
        name = f"stage86_t{T}_score_rows.json"
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.replay(dict(self.files, **{name: b'{"stage":86,"stage":86}'}))

    def test_reject_wrong_trial(self):
        for t in (0, 5, True, 1.0, "3"):
            with self.subTest(trial=t), self.assertRaisesRegex(ValueError, "trial"):
                v.inputs(Path("fixture"), t)
        self.assertEqual([v.trial_id(t) for t in v.TRIALS], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
