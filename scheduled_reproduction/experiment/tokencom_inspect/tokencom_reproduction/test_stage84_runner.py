"""Lightweight tests for stage84. No model imports, dataset, or training required."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run_stage84_multiseed as r


class Tensor:
    """Minimal receiver tensor adapter to exercise the generation boundary."""
    def __init__(self, values):
        self.data = values

    def long(self):
        return self

    def bool(self):
        return self

    def reshape(self, *shape):
        return Tensor(self.data.reshape(*shape))

    def reshape_as(self, x):
        return self.reshape(*x.data.shape)

    def clone(self):
        return Tensor(self.data.copy())

    def numpy(self):
        return self.data


class FakeGenerator:
    torch = SimpleNamespace(from_numpy=Tensor)

    def __init__(self, leak=False):
        self.seen = []
        self.leak = leak

    def generate(self, rx, ref, mask, seed, label, mode):
        self.seen.append((rx.data, ref.data, mask.data, seed, label, mode))
        self.calls, self.label, self.mode = 2, label, mode
        out = rx.clone()
        out.data[mask.data] = 42 + int(self.leak and label == 999)
        return out, self.calls


def inputs():
    tokens = np.arange(40*256, dtype="<i4").reshape(40, 256) % 1024
    images = [dict(image_index=i, label=i % 10, imagenet_id=r.LABELS[i % 10], source_index=i,
                   image_sha256=f"file{i}", pixel_sha256=f"pixels{i}", ids_sha256=r.id_hash(t))
              for i, t in enumerate(tokens)]
    links = [dict(image_index=i, snr_db=db, image_sha256=f"file{i}", phy_sha256=f"frame{i}_{db}",
                  before=2, stem=f"im{i:02d}_db{db}") for i, db in product(range(40), r.SNRS)]

    def frame(c):
        tx = tokens[c["image_index"]]
        rx = tx.copy()
        rx[[0, 9]] += 1
        mask = np.arange(256) < 4
        if c["image_index"] == 0 and c["snr_db"] == 8:
            mask[:] = False
        return SimpleNamespace(tx=tx, rx=rx, mask=mask)
    return images, tokens, links, frame


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.images, self.tokens, self.links, self.frame = inputs()

    def cases(self):
        with patch.object(r, "frame", self.frame):
            return r.make_cases(self.images, self.tokens, self.links)

    def test_grid_and_shards(self):
        cases = self.cases()
        self.assertEqual(len({c["key"] for c in cases}), 480)
        self.assertEqual([c["key"] for c in cases if c["probe_999"]],
                         ["im00_db6_seed20261124_c0", "im01_db8_seed20261124_c0"])
        for j in range(3):
            for limit in (10, 20, 30, 40):
                block = r.shard_cases({"cases": cases}, j, limit)
                self.assertEqual({c["seed"] for c in block}, {r.SEEDS[j]})
                self.assertEqual([(c["image_index"], c["snr_db"], c["class_mode"]) for c in block],
                                 list(product(range(limit), (6, 8), (0, 1))))
        for shard, limit in ((-1, 40), (3, 10), (0, 9)):
            with self.assertRaises(ValueError):
                r.shard_cases({"cases": cases}, shard, limit)

    def test_label_instead_of_imagenet_id_is_rejected(self):
        self.images[1]["imagenet_id"] = self.images[1]["label"]
        with self.assertRaisesRegex(ValueError, "label"):
            self.cases()

    def test_duplicate_decoded_image(self):
        self.images[-1]["pixel_sha256"] = self.images[0]["pixel_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.cases()

    def test_token_pin(self):
        self.tokens[3, 10] = 17
        with self.assertRaisesRegex(ValueError, "digest"):
            self.cases()

    def test_missing_reception(self):
        self.links.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.cases()

    def test_duplicate_reception(self):
        self.links[-1] = self.links[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.cases()

    def test_stale_error_count(self):
        self.links[3]["before"] += 1
        with self.assertRaisesRegex(ValueError, "error count"):
            self.cases()

    def test_received_reference_and_dropped_labels(self):
        c = self.cases()[0]
        h = self.frame(c)
        gen = FakeGenerator()
        ids, n, probe = r.generate(gen, c, h.rx, h.mask)
        self.assertEqual((n, probe), (2, True))
        self.assertEqual([row[-2:] for row in gen.seen], [(0, 0), (999, 0)])
        for rx, ref, mask, seed, _, _ in gen.seen:
            np.testing.assert_array_equal(rx.ravel(), h.rx)
            np.testing.assert_array_equal(ref, rx)
            self.assertFalse(np.shares_memory(rx, ref))
            self.assertFalse(np.array_equal(ref.ravel(), h.tx))
            self.assertEqual(seed, 20261124)
            np.testing.assert_array_equal(mask.ravel(), h.mask)
        np.testing.assert_array_equal(ids[~h.mask], h.rx[~h.mask])

    def test_probe_detects_label_leak(self):
        c = self.cases()[0]
        h = self.frame(c)
        with self.assertRaisesRegex(ValueError, "dummy label"):
            r.generate(FakeGenerator(leak=True), c, h.rx, h.mask)

    def test_supplied_label(self):
        c = self.cases()[13]
        h = self.frame(c)
        gen = FakeGenerator()
        _, n, probe = r.generate(gen, c, h.rx, h.mask)
        self.assertEqual((n, probe), (2, None))
        self.assertEqual([row[-2:] for row in gen.seen], [(217, 1)])

    def test_empty_mask_no_network_even_with_residual_errors(self):
        c = self.cases()[6]
        h = self.frame(c)
        ids, n, probe = r.generate(None, c, h.rx, h.mask)
        row = r.receipt(c, "pin", 0, h, ids, n, probe)
        self.assertEqual((n, row["masked"], row["after"], row["unmasked_errors"]), (0, 0, 2, 2))
        self.assertIsNone(probe)
        self.assertEqual(row["origin"], "empty_crc_passthrough")
        np.testing.assert_array_equal(ids, h.rx)

    def test_actual_errors_and_retained_correct_hits(self):
        c = self.cases()[0]
        h = self.frame(c)
        ids = h.rx.copy()
        ids[0] = h.tx[0]
        ids[1] += 17
        row = r.receipt(c, "pin", 0, h, ids, 4, True)
        self.assertEqual([row[k] for k in ("before", "repaired", "spoiled", "after", "masked_correct",
                                          "unmasked_errors", "conditioned_steps", "dropped_steps")],
                         [2, 1, 1, 2, 3, 1, 0, 4])
        self.assertEqual(row["ter_af"], 3 / 256)

    def test_unmasked_edit_and_wrong_shard(self):
        c = self.cases()[0]
        h = self.frame(c)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            r.receipt(c, "pin", 0, h, h.tx, 4, True)
        with self.assertRaisesRegex(ValueError, "shard"):
            r.receipt(c, "pin", 1, h, h.rx, 4, True)

    def test_malformed_ids(self):
        for ids in (np.zeros(256, dtype="<i8"), np.zeros(255, dtype="<i4"),
                    np.full(256, -1, dtype="<i4"), np.full(256, 1024, dtype="<i4")):
            with self.assertRaisesRegex(ValueError, "invalid ID"):
                r.id_hash(ids)

    def test_atomic_resume_rejects_orphan_and_receipt_drift(self):
        c = self.cases()[0]
        h = self.frame(c)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / (c["key"] + ".json")
            arr = path.with_suffix(".npz")
            self.assertFalse(r.completed(path, c, "pin", 0, h))
            pin = r.store_ids(arr, h.rx)
            self.assertEqual(pin, r.store_ids(arr, h.rx))
            with self.assertRaisesRegex(ValueError, "orphan"):
                r.store_ids(arr, h.tx)
            row = r.receipt(c, "pin", 0, h, h.rx, 2, True)
            row["array_sha256"] = pin
            r.save(path, row)
            self.assertTrue(r.completed(path, c, "pin", 0, h))
            for changes in ({"before": 7}, {"probe_999_exact": 1}, {"class_mode": False}, {"plan_sha256": "bad"}):
                path.write_text(json.dumps(dict(row, **changes)), encoding="utf8")
                with self.assertRaises(ValueError):
                    r.completed(path, c, "pin", 0, h)

    def test_no_audit_on_partial_panel(self):
        plan = dict(cases=self.cases())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            with patch.object(r, "OUT", Path(tmp)), patch.object(r, "AUDIT", path), \
                    patch.object(r, "read_plan", return_value=(plan, "pin")):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    r.verify()
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
