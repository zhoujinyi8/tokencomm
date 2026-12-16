"""Synthetic checks of the final, read-only audit across four channel draws."""
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import verify_stage86_complete as audit


IMAGE_PIN = "a"*64


def fixture():
    """A complete grid, one empty frame and one frame with two missed IDs."""
    links, documents = {}, {}
    for t in range(1, 5):
        frames, scores = {}, {}
        documents[t] = dict(trial=t, frames=frames, scores=scores)
        for i, s in product(range(40), (6, 8)):
            stem = f"im{i:02d}_db{s}_t{t}"
            empty = (t, i, s) == (1, 0, 6)
            missed = 2 if (t, i, s) == (2, 32, 6) else 0
            phy = audit.sha(stem.encode())
            links[stem] = dict(stem=stem, crc_masked=0 if empty else 4, crc_missed=missed,
                               phy_sha256=phy)
            rows = {}
            frames[stem] = dict(generated=rows)
            first = 1 if (t, s) == (1, 6) else 0
            for m in (0, 1):
                parents = [phy]
                for z in (20261124, 20261125, 20261126):
                    key = f"{stem}_seed{z}_c{m}"
                    probe = i == first and z == 20261124 and m == 0
                    row = dict(key=key, image_index=i, trial=t, snr_db=s, seed=z, class_mode=m,
                               steps=0 if empty else audit.steps(4), unmasked_errors=missed,
                               probe_999_exact=True if probe else None)
                    rows[key] = row
                    digest = audit.sha((json.dumps(row, indent=2) + "\n").encode())
                    scores[key] = dict(role="generated", parents=[digest])
                    parents.append(digest)
                scores[f"{stem}_vote_c{m}"] = dict(role="unanimous", parents=parents)
    return links, documents


class CompleteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.links, cls.docs = fixture()
        cls.report = audit.reconstruct(IMAGE_PIN, cls.links, cls.docs)

    def rebuild(self):
        return audit.reconstruct(IMAGE_PIN, self.links, self.docs)

    def replay(self, raw, initial=480):
        baseline = dict(images=40, seeds=list(audit.SEEDS), repetitions_per_snr=1,
                        physical_receptions=80, new_generations=initial, unanimous_outputs=160)
        data = {"stage86_plan": dict(images_sha256=IMAGE_PIN), "stage85_phy": dict(rows=list(self.links.values()))}
        with patch.object(Path, "read_bytes", return_value=raw), \
             patch.object(Path, "write_bytes", side_effect=AssertionError("read-only replay")), \
             patch.object(audit, "load", side_effect=lambda _, key, pin: data[key]), \
             patch.object(audit.receipts.first, "verify", return_value=(baseline, {})), \
             patch.object(audit.receipts, "verify", side_effect=lambda _, t: {"document": self.docs[t]}), \
             patch("builtins.print"):
            return audit.verify(Path("fixture"))

    def test_complete_replay(self):
        result = self.replay(audit.encoded(self.report))
        self.assertEqual(result["completed_cases"], 1920)
        self.assertEqual(result["physical_receptions"], 320)
        self.assertEqual(result["paired_coordinates"], 960)
        self.assertEqual(result["trials"], [1, 2, 3, 4])
        self.assertEqual(result["images_sha256"], IMAGE_PIN)
        self.assertEqual(list(result["case_sha256"])[:3],
                         ["im00_db6_t1_seed20261124_c0", "im00_db6_t1_seed20261124_c1",
                          "im00_db6_t1_seed20261125_c0"])

    def test_empty_mask_and_calls(self):
        r = self.report
        self.assertEqual(r["empty_crc_passthrough"], 6)
        self.assertEqual(r["fresh_cases"], 1914)
        self.assertEqual(r["decoding_calls"], 1922)
        self.assertEqual(r["reported_conditioned_steps"], 957*audit.steps(4))
        self.assertEqual(r["reported_dropped_steps"], 957*audit.steps(4))
        self.assertEqual(r["probe_steps"], 8*audit.steps(4))
        self.assertEqual(r["transformer_calls"], 1922*audit.steps(4))
        self.assertEqual(r["probe_keys"][:2], ["im00_db8_t1_seed20261124_c0", "im01_db6_t1_seed20261124_c0"])

    def test_physical_misses_counted_once(self):
        self.assertEqual(self.report["crc_missed_input_ids"], 2)
        self.assertEqual(self.report["retained_unmasked_errors"], 12)
        with patch.dict(self.links["im32_db6_t2"], crc_missed=0), self.assertRaisesRegex(ValueError, "missed ID"):
            self.rebuild()

    def test_no_reference_reuse(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            self.replay(audit.encoded(self.report), initial=1920)

    def test_reject_wrong_trial(self):
        with patch.dict(self.docs, {4: self.docs[3]}), self.assertRaisesRegex(ValueError, "reception coverage"):
            self.rebuild()

    def test_reject_missing_draw(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.reconstruct(IMAGE_PIN, self.links, {k: self.docs[k] for k in (1, 2, 3)})

    def test_reject_changed_coordinates(self):
        row = self.docs[1]["frames"]["im00_db6_t1"]["generated"]["im00_db6_t1_seed20261124_c0"]
        for k, v in (("seed", 20261126), ("snr_db", 8), ("class_mode", 1), ("image_index", 5)):
            with self.subTest(k=k), patch.dict(row, {k: v}), self.assertRaisesRegex(ValueError, "coordinate"):
                self.rebuild()

    def test_reject_missing_vote(self):
        votes = self.docs[1]["scores"]
        with patch.dict(votes), self.assertRaisesRegex(ValueError, "score count"):
            del votes["im00_db8_t1_vote_c0"]
            self.rebuild()

    def test_reject_mixed_parents(self):
        vote = self.docs[1]["scores"]["im00_db6_t1_vote_c1"]
        other = self.docs[1]["scores"]["im00_db8_t1_vote_c1"]
        with patch.dict(vote, parents=other["parents"]), self.assertRaisesRegex(ValueError, "vote parents"):
            self.rebuild()

    def test_reject_modified_generation(self):
        row = self.docs[1]["frames"]["im00_db8_t1"]["generated"]["im00_db8_t1_seed20261124_c0"]
        with patch.dict(row, elapsed_seconds=2.0), self.assertRaisesRegex(ValueError, "generation digest"):
            self.rebuild()
        with patch.dict(row, probe_999_exact=None), self.assertRaisesRegex(ValueError, "probe order"):
            self.rebuild()

    def test_reject_altered_audit(self):
        pins = self.report["case_sha256"].copy()
        pins[next(iter(pins))] = "0"*64
        for k, v in (("case_sha256", pins), ("complete", 1), ("transformer_calls", 0)):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "audit bytes"):
                self.replay(audit.encoded(dict(self.report, **{k: v})))

    def test_reject_noncanonical_bytes(self):
        with self.assertRaisesRegex(ValueError, "audit bytes"):
            self.replay(audit.encoded(self.report) + b"\n")


if __name__ == "__main__":
    unittest.main()
