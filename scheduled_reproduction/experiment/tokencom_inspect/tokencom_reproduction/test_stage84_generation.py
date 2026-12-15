"""Self-contained checks of the public Stage 84 receipt replay."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import verify_stage84_generation as g


def make_case(image=0, db=6, seed=20261124, mode=0):
    stem = f"im{image:02d}_db{db}"
    return dict(key=f"{stem}_seed{seed}_c{mode}", stem=stem, image_index=image, snr_db=db,
                image_sha256="4"*64, phy_sha256="5"*64, seed=seed, class_mode=mode,
                imagenet_id=g.LABELS[image % 10], probe_999=(image == mode == 0 and seed == 20261124))


def example(case):
    mode = case["class_mode"]
    return dict(case, plan_sha256=g.PLAN, ids_sha256="3"*64, shard=case["seed"]-20261124,
                path=("receiver_crc_without_cmi", "receiver_crc_with_cmi")[mode],
                origin="fresh", masked=32, before=7, after=8, repaired=3, spoiled=4,
                masked_correct=25, ter_af=25/256, unmasked_errors=1, steps=9,
                dropped_steps=0 if mode else 9, conditioned_steps=9 if mode else 0,
                dummy_label=None if mode else 0, provided_label=case["imagenet_id"] if mode else None,
                probe_999_exact=True if case["probe_999"] else None, array_sha256="6"*64,
                torch_version="2.14.0+cpu", worker_pid=3003, elapsed_seconds=2.125)


def stored_hash(row):
    return sha256((json.dumps(row, indent=2)+"\n").encode()).hexdigest()


def link():
    return dict(before=7, crc_masked=32, crc_missed=1, tx_sha256="1"*64, rx_sha256="2"*64)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.case = make_case()
        self.row = example(self.case)

    def test_reconstruct_even_if_public_keys_were_sorted(self):
        scrambled = json.loads(json.dumps(self.row, sort_keys=True))
        self.assertEqual(g.receipt_hash(self.case, link(), scrambled), stored_hash(self.row))

    def test_schedule_counts(self):
        self.assertEqual([g.steps(n) for n in (0, 1, 4, 32, 123, 124, 168, 256)], [0, 1, 3, 9, 20, 21, 25, 32])
        for n in (-1, True, 257, 16.):
            with self.assertRaises(ValueError):
                g.steps(n)

    def test_empty_crc_does_not_imply_zero_errors(self):
        c = make_case(1)
        inputs = dict(link(), crc_masked=0, crc_missed=7)
        row = dict(example(c), masked=0, unmasked_errors=7, after=7, repaired=0, spoiled=0,
                   origin="empty_crc_passthrough", ids_sha256=inputs["rx_sha256"], steps=0,
                   dropped_steps=0, masked_correct=0, ter_af=0., torch_version=None)
        self.assertEqual(g.receipt_hash(c, inputs, row), stored_hash(row))
        with self.assertRaises(ValueError):
            g.receipt_hash(c, inputs, dict(row, ids_sha256="3"*64))

    def test_token_conservation(self):
        for changes in (dict(repaired=-1), dict(repaired=7), dict(spoiled=27), dict(after=9),
                        dict(unmasked_errors=0), dict(masked_correct=3), dict(ter_af=8/256)):
            with self.assertRaises(ValueError):
                g.receipt_hash(self.case, link(), dict(self.row, **changes))

    def test_strict_fields(self):
        for changes in (dict(class_mode=False), dict(before=7.), dict(probe_999_exact=1),
                        dict(plan_sha256="0"*64), dict(extra_metadata=0)):
            with self.assertRaises(ValueError):
                g.receipt_hash(self.case, link(), dict(self.row, **changes))

    def test_probe_and_drop_counts(self):
        for changes in (dict(probe_999_exact=False), dict(dummy_label=999), dict(steps=8, dropped_steps=8),
                        dict(dropped_steps=8), dict(conditioned_steps=1), dict(provided_label=0)):
            with self.assertRaises(ValueError):
                g.receipt_hash(self.case, link(), dict(self.row, **changes))

    def test_supplied_imagenet_class(self):
        c = make_case(1, 8, 20261125, 1)
        row = example(c)
        self.assertEqual(row["provided_label"], 217)
        self.assertEqual(g.receipt_hash(c, link(), row), stored_hash(row))
        for changes in (dict(provided_label=1), dict(dummy_label=0), dict(conditioned_steps=0),
                        dict(probe_999_exact=True), dict(shard=2)):
            with self.assertRaises(ValueError):
                g.receipt_hash(c, link(), dict(row, **changes))

    def test_id_digest_consistency(self):
        for h in ("1"*64, "2"*64, "A"*64, "3"*63):
            with self.assertRaises(ValueError):
                g.receipt_hash(self.case, link(), dict(self.row, ids_sha256=h))

    def test_worker_metadata(self):
        for changes in (dict(worker_pid=0), dict(elapsed_seconds=float("nan")), dict(elapsed_seconds=-.25),
                        dict(torch_version="changed")):
            with self.assertRaises(ValueError):
                g.receipt_hash(self.case, link(), dict(self.row, **changes))

    def test_pinned_json(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.json"
            p.write_bytes(b"{}")
            pin = sha256(b"{}").hexdigest()
            self.assertEqual(g.load(tmp, "sample", pin), {})
            p.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                g.load(tmp, "sample", pin)


class ReceptionTests(unittest.TestCase):
    def setUp(self):
        # These errors occupy two packets. The second packet passes CRC.
        p = np.random.Generator(np.random.PCG64(123)).permutation(256)
        def bits(*indices):
            mask = np.zeros(256, dtype=bool)
            mask[p[list(indices)]] = True
            return np.packbits(mask).tobytes().hex()
        self.image = dict(image_index=0, image_sha256="0"*64, ids_sha256="1"*64)
        self.frame = dict(image_index=0, snr_db=6, stem="im00_db6", trial=0, image_sha256="0"*64,
                          tx_sha256="1"*64, rx_sha256="2"*64,
                          perm_sha256=sha256(p.astype("<i8").tobytes()).hexdigest(),
                          before_bits=bits(0, 65), crc_bits=bits(0, 64, 128, 192),
                          oracle_bits=bits(0, 64, 128, 192, 1, 65, 129, 193),
                          before=2, crc_masked=4, oracle_masked=8, crc_missed=1)
        self.incomplete = bits(0, 64, 128, 193)

    def test_packet_membership(self):
        g.reception(self.frame, self.image, 123)
        for changes in (dict(crc_bits=self.incomplete), dict(oracle_bits=self.frame["crc_bits"]),
                        dict(crc_missed=0), dict(before=1), dict(oracle_masked=16)):
            with self.assertRaises(ValueError):
                g.reception(dict(self.frame, **changes), self.image, 123)

    def test_physical_source(self):
        for changes in (dict(trial=1), dict(tx_sha256="3"*64), dict(rx_sha256="1"*64),
                        dict(stem="im01_db6"), dict(snr_db=8)):
            with self.assertRaises(ValueError):
                g.reception(dict(self.frame, **changes), self.image, 123)
        with self.assertRaisesRegex(ValueError, "permutation"):
            g.reception(self.frame, self.image, 456)

    def test_rank_major_selection_and_prior_exclusion(self):
        def h(i):
            return f"{i:064x}"
        rows = [dict(image_index=i, source_index=10*(i % 10)+1+i//10, label=i % 10, imagenet_id=g.LABELS[i % 10],
                     image_sha256=h(i), pixel_sha256=h(i+40)) for i in range(40)]
        selection = sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        images = dict(rows=[dict(r, ids_sha256=h(i+80)) for i, r in enumerate(rows)],
                      stage=84, images=40, matched_historical_ids=2560, tokens_sha256=h(120),
                      selection_sha256=selection, vqgan_sha256=h(121))
        plan = dict(selection_sha256=selection, tokens_sha256=h(120),
                    weights={"pretrained/official_tokcom/last.ckpt": h(121)})
        old = dict(cases=[dict(image_sha256=h(i)) for i in range(122, 132)])
        g.check_image_grid(images, old, plan)
        for change in (dict(image_sha256=h(122)), dict(pixel_sha256=h(41)), dict(source_index=0),
                       dict(label=3), dict(imagenet_id=1)):
            amended = [dict(images["rows"][0], **change), *images["rows"][1:]]
            with self.assertRaises(ValueError):
                g.check_image_grid(dict(images, rows=amended), old, plan)


class AuditTests(unittest.TestCase):
    def setUp(self):
        cases = [make_case(i, db, z, m) for i, db, z, m in product(range(40), g.SNRS, g.SEEDS, (0, 1))]
        self.plan = dict(cases=cases, images_sha256="a"*64, phy_manifest_sha256="b"*64)
        self.links = {c["stem"]: link() for c in cases}
        self.frames = {k: dict(generated={}) for k in self.links}
        for c in cases:
            self.frames[c["stem"]]["generated"][c["key"]] = example(c)
        self.audit = dict(stage=84, complete=True, all_checks_passed=True, plan_sha256=g.PLAN,
                          analysis_plan_sha256=g.ANALYSIS, completed_cases=480,
                          case_sha256={c["key"]: stored_hash(example(c)) for c in cases},
                          physical_receptions=80, paired_coordinates=240, probe_999_exact=2,
                          probe_keys=["im00_db6_seed20261124_c0", "im00_db8_seed20261124_c0"],
                          unmasked_edits=0, empty_crc_passthrough=0, fresh_cases=480,
                          reported_conditioned_steps=2160, reported_dropped_steps=2160,
                          runner_sha256=g.RUNNER, images_sha256="a"*64, phy_manifest_sha256="b"*64)

    def verify(self):
        with patch.object(g, "inputs", return_value=(self.plan, self.links)):
            return g.verify(Path("."), {"frames": self.frames}, self.audit)

    def test_complete_panel(self):
        self.assertEqual(self.verify()["verified_generation_receipts"], 480)

    def test_missing_or_extra_coordinate(self):
        block = self.frames["im02_db6"]["generated"]
        block["extra"] = block.pop(next(iter(block)))
        with self.assertRaisesRegex(ValueError, "generation coverage"):
            self.verify()
        self.frames.pop("im02_db6")
        with self.assertRaisesRegex(ValueError, "reception coverage"):
            self.verify()

    def test_metadata_drift_invalidates_hash(self):
        self.frames["im39_db8"]["generated"]["im39_db8_seed20261126_c1"]["worker_pid"] += 1
        with self.assertRaisesRegex(ValueError, "receipt digests"):
            self.verify()

    def test_modified_audit(self):
        self.audit["probe_999_exact"] = 1
        with self.assertRaisesRegex(ValueError, "audit"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
