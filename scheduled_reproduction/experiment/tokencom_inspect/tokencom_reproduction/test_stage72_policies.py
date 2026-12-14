"""Synthetic policy and hash checks. No training data or decoder required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import audit_stage72_policies as audit


def save(path, record):
    blob = json.dumps(record).encode()
    path.write_bytes(blob)
    return audit.digest(blob)


class PolicyAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="stage72_")
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        lookup = patch.object(audit, "RUN", self.run)
        lookup.start()
        self.addCleanup(lookup.stop)
        cache = self.run / "stage72_cases"
        cache.mkdir()
        plan = dict(manifest_sha256="manifest", checkpoint_sha256="checkpoint", backend_sha256="backend")
        save(self.run / "stage72_plan.json", plan)
        build = save(self.run / "stage68_native_build.json", dict(binary_sha256="backend"))
        image = self.run / "black.png"
        Image.new("RGB", (256, 256)).save(image)
        self.good, self.bad = audit.digest(b"good"), audit.digest(b"bad")
        pixels = np.full((1, 3, 256, 256), 0.5, dtype="<f4")
        npz = cache / (self.good + ".npz")
        np.savez_compressed(npz, pixels=pixels)
        self.good_path = npz.with_suffix(".json")
        self.good_row = dict(received_sha256=self.good, checkpoint_sha256="checkpoint", backend_sha256="backend",
                             model_state_unchanged=True, outcome="decoded_finite", pid=1,
                             array_sha256=audit.digest(npz.read_bytes()), pixel_sha256=audit.digest(pixels.tobytes()))
        save(self.good_path, self.good_row)
        save(cache / (self.bad + ".json"), dict(received_sha256=self.bad, checkpoint_sha256="checkpoint",
             backend_sha256="backend", model_state_unchanged=True, outcome="boundary_bypass_width", pid=1))
        self.inputs = {self.good: [], self.bad: []}
        ref_sha = audit.digest(image.read_bytes())
        for i in range(300):
            case = dict(case_index=i, image_index=i % 50 // 5, trial=i % 5, snr_db=audit.SNR[i // 50],
                        original_image_path=str(image), original_image_sha256=ref_sha)
            for j, name in enumerate(audit.POLICIES):
                h = self.good if i % 5 < j else self.bad
                row = dict(received_sha256=h, byte_exact=(h == self.good and i % 5 == 0),
                           forward_qam_symbols=26 * (1 + j), logical_feedback_events=j)
                self.inputs[h].append((case, name, row))
        frozen = dict(build_sha256=build, checkpoint_sha256="checkpoint",
                      clean=[dict(sha256=self.good, expected_pixel_sha256=self.good_row["pixel_sha256"])])
        self.frozen = frozen
        self.old = dict(native_indices=[0], cases=[dict(received_sha256=self.good)])
        inventory = patch.object(audit, "inventory", return_value=("manifest", frozen, self.old, self.inputs))
        inventory.start()
        self.addCleanup(inventory.stop)

    def test_deduplicate_then_score_full_denominator(self):
        result = audit.audit()
        self.assertEqual((result["distinct_decodes"], result["reused_occurrences"]), (2, 898))
        self.assertFalse(result["stage68_shared_inputs"]["available"])
        self.assertFalse(result["independent_replay_all_inputs"])
        for j, name in enumerate(audit.POLICIES):
            policy = result["per_policy"][name]
            self.assertEqual(policy["decoded"], j * 60)
            self.assertEqual(policy["decoded_corrupted"], 60 if j == 2 else 0)
            for group in policy["per_snr"].values():
                self.assertEqual(group["frames"], 50)
                self.assertEqual(group["erasures"], 50 - 10 * j)
                self.assertIsNone(group["whole_group_mean_psnr_db"])
                if j == 0:
                    self.assertIsNone(group["conditional_mean_psnr_db"])
                else:
                    self.assertAlmostEqual(group["conditional_mean_psnr_db"], 6.0205999133)
        pair = result["paired_deltas"]["header_front_minus_header_z"]["7.5"]
        self.assertEqual(pair["identical_inputs_reused"], 40)
        self.assertEqual(pair["net_decoded_gain"], 10)
        self.assertEqual(pair["mean_forward_qam_delta"], 26)
        self.assertEqual(pair["all_coordinate_pairs"]["both_finite"], 10)
        self.assertEqual(pair["changed_input_pairs"]["both_finite"], 0)
        self.assertIsNone(pair["changed_input_pairs"]["paired_mean_psnr_delta_db"])
        self.assertEqual(result["detail_sha256"], audit.digest((self.run / "stage72_policy_details.json").read_bytes()))

    def test_overlap_is_compared_against_each_independent_pass(self):
        pins = {}
        (self.run / "stage68_cases").mkdir()
        for n in (1, 2):
            key = f"stage68_cases/pass{n}_case000.json"
            pins[key] = save(self.run / key, dict(case_index=0, phase=f"pass{n}", pid=n+1, input_sha256=self.good,
                backend_sha256="backend", plan_sha256=audit.PLAN68_SHA, outcome="decoded_finite",
                pixel_sha256=self.good_row["pixel_sha256"] if n == 1 else audit.digest(b"changed")))
        save(self.run / "stage68_boundary_audit.json", dict(all_checks_passed=True, plan_sha256=audit.PLAN68_SHA,
             clean_reference_exact=110, case_receipt_sha256=pins))
        replay = audit.audit()["stage68_shared_inputs"]["by_pass"]
        self.assertEqual(replay["pass1"]["counts"], {"pixels_exact": 1})
        self.assertEqual(replay["pass2"]["counts"], {"pixels_changed": 1})
        self.assertEqual(replay["pass2"]["different_pid_observed"], 1)
        self.assertEqual(replay["pass2"]["discrepancies"][0]["received_sha256"], self.good)

    def test_bad_pixels_or_provenance_rejected(self):
        for edit in (dict(checkpoint_sha256="other"), dict(received_sha256=self.bad), dict(backend_sha256="other"),
                     dict(array_sha256="invalid"), dict(model_state_unchanged=False), dict(outcome="timeout")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                save(self.good_path, {**self.good_row, **edit})
                audit.audit()

    def test_bad_clean_reference_rejected(self):
        self.frozen["clean"][0]["expected_pixel_sha256"] = audit.digest(b"changed")
        with self.assertRaises(ValueError):
            audit.audit()

    def test_mismatched_coordinates_rejected(self):
        self.inputs[self.good].pop()
        with self.assertRaises(ValueError):
            audit.audit()


if __name__ == "__main__":
    unittest.main()
