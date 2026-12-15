"""Lightweight checks for the stage84 image selection and immutable token handoff."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import prepare_stage84_images as images


def fake_hash(index):
    return images.digest(str(index).encode())


def archive(tokens):
    f = io.BytesIO()
    np.savez_compressed(f, tokens=tokens)
    return f.getvalue()


class Stage84Selection(unittest.TestCase):
    def setUp(self):
        self.records = [dict(label=j//10, sha256=fake_hash(j), pixel_sha256=fake_hash(j+100))
                        for j in range(100)]
        self.controls = [dict(source_index=j*10, label=j, class_name=images.NAMES[j],
                              image_sha256=fake_hash(j*10)) for j in range(10)]
        self.rows = [dict(image_index=i, source_index=(i%10)*10+i//10+1, label=i%10,
                          imagenet_id=images.LABELS[i%10],
                          image_sha256=fake_hash((i%10)*10+i//10+1),
                          pixel_sha256=fake_hash((i%10)*10+i//10+101)) for i in range(40)]
        pin = patch.object(images, "SELECTION", images.canonical(self.rows))
        pin.start()
        self.addCleanup(pin.stop)

    def test_rank_major_order_and_class_balance(self):
        rows = images.select(self.records, self.controls)
        self.assertEqual(self.rows, rows)
        for offset in range(0, 40, 10):
            self.assertEqual([r["imagenet_id"] for r in rows[offset:offset+10]],
                             [0, 217, 482, 491, 497, 566, 569, 571, 574, 701])

    def test_reject_short_grid(self):
        with self.assertRaisesRegex(ValueError, "development grid"):
            images.select(self.records[:-1], self.controls)

    def test_reject_wrong_label_order(self):
        self.records[7]["label"] = 1
        with self.assertRaisesRegex(ValueError, "label order"):
            images.select(self.records, self.controls)

    def test_duplicate_original_or_decoded_pixels(self):
        for key in ("sha256", "pixel_sha256"):
            rows = [dict(r) for r in self.records]
            rows[22][key] = rows[40][key]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                images.select(rows, self.controls)

    def test_changed_historical_control(self):
        self.controls[0]["image_sha256"] = fake_hash(1)
        with self.assertRaisesRegex(ValueError, "stage26 exclusion"):
            images.select(self.records, self.controls)

    def test_reject_changed_image_order_within_class(self):
        self.records[2], self.records[3] = self.records[3], self.records[2]
        with self.assertRaisesRegex(ValueError, "pinned selection"):
            images.select(self.records, self.controls)

    def test_tokens_shape_dtype_and_range(self):
        images.verify_tokens(np.zeros((40, 256), "<i4"))
        for bad in (np.zeros((39, 256), "<i4"), np.zeros((40, 256), ">i4"),
                    np.zeros((40, 256), np.float32), np.full((40, 256), -1, "<i4"),
                    np.full((40, 256), 1024, "<i4")):
            with self.assertRaises(ValueError):
                images.verify_tokens(bad)

    def test_all_control_ids_compared(self):
        reference = np.zeros((10, 256), "<i4")
        pin = images.digest(reference.tobytes())
        with patch.object(images, "BASELINE", pin):
            self.assertEqual(images.control_ids(reference.copy(), reference), pin)
            mismatch = reference.copy()
            mismatch[-1, -1] = 1
            with self.assertRaisesRegex(ValueError, "historical token mismatch"):
                images.control_ids(mismatch, reference)

    def sample(self):
        tokens = np.repeat(np.arange(40, dtype="<i4")[:, None], 256, axis=1)
        data = archive(tokens)
        rows = [dict(r, ids_sha256=images.digest(v.tobytes())) for r, v in zip(self.rows, tokens)]
        versions = {k: "1.0" for k in ("torch", "torchvision", "numpy", "Pillow", "omegaconf")}
        return data, dict(**images.protocol(), rows=rows, versions=versions,
                          tokens_sha256=images.digest(data))

    def test_public_schema_excludes_paths(self):
        _, doc = self.sample()
        images.verify_public(doc)
        with self.assertRaisesRegex(ValueError, "document fields"):
            images.verify_public(dict(doc, local_path="private"))
        doc["rows"][0]["filename"] = "private"
        with self.assertRaisesRegex(ValueError, "public image selection"):
            images.verify_public(doc)

    def test_public_reject_duplicates_and_drift(self):
        _, doc = self.sample()
        with self.assertRaisesRegex(ValueError, "protocol drift"):
            images.verify_public(dict(doc, matched_historical_ids=2559))
        doc["rows"][1]["ids_sha256"] = doc["rows"][0]["ids_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate token vectors"):
            images.verify_public(doc)

    def test_archive_pin_and_row_digest(self):
        data, doc = self.sample()
        images.verify_archive(data, doc)
        with self.assertRaisesRegex(ValueError, "archive hash"):
            images.verify_archive(data + b"x", doc)
        doc["rows"][0]["ids_sha256"] = fake_hash(999)
        with self.assertRaisesRegex(ValueError, "individual IDs"):
            images.verify_archive(data, doc)

    def test_no_overwrite_and_exact_orphan_recovery(self):
        data, doc = self.sample()
        with tempfile.TemporaryDirectory() as d:
            dest, npz = Path(d)/"images.json", Path(d)/"tokens.npz"
            npz.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "inconsistent orphan"):
                images.publish(data, doc, dest, npz)
            self.assertFalse(dest.exists())
            self.assertEqual(npz.read_bytes(), b"old")
            npz.write_bytes(data)
            images.publish(data, doc, dest, npz)
            self.assertEqual(json.loads(dest.read_bytes()), doc)
            with self.assertRaisesRegex(ValueError, "existing manifest"):
                images.publish(data, doc, dest, npz)


if __name__ == "__main__":
    unittest.main()
