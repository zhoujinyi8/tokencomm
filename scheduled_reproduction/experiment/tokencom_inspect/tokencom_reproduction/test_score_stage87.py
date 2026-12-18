"""Offline synthetic checks. No training/test images, checkpoints or torch required."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import score_stage87 as s


def quality():
    return dict(psnr_raw=19.5, lpips_normalized=0.22, clip_clipped=0.81, pixel_sha256="a" * 64)


def source(i):
    return dict(image_index=i, source_sha256=sha256(str(i).encode()).hexdigest())


def packet():
    tx = np.arange(256, dtype="<i4")
    rx = tx.copy()
    rx[0] = 257
    return SimpleNamespace(tx=tx, rx=rx, mask=np.arange(256) < 4)


def cases():
    rows = []
    for t in s.job.TRIALS:
        for i in range(40):
            for db in s.job.SNRS:
                stem = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
                for z in s.job.SEEDS:
                    rows.append(dict(key=f"{stem}_seed{z}_c1", image_index=i, snr_db=db, trial=t, stem=stem,
                                     image_sha256=source(i)["source_sha256"], seed=z))
    return rows


def anchors():
    return {stem: dict(score=quality()) for stem in s.ANCHORS}


class ControlChecks(unittest.TestCase):
    def test_tolerance_and_mask(self):
        scores = {k: quality() for k in s.ANCHORS}
        scores[s.ANCHORS[0]]["psnr_raw"] += 5e-5
        doc = s.control_report(scores, anchors(), "1" * 64)
        self.assertEqual(len(doc["records"]), 2)
        self.assertGreater(doc["records"][s.ANCHORS[0]]["absolute_drift"]["psnr_raw"], 0)

    def test_reject_pixel_or_quality_drift(self):
        for metric, wrong in (("psnr_raw", 19.51), ("clip_clipped", .85), ("lpips_normalized", .21),
                              ("lpips_normalized", float("nan")), ("pixel_sha256", "b" * 64)):
            with self.subTest(metric=metric):
                scores = {k: quality() for k in s.ANCHORS}
                scores[s.ANCHORS[1]][metric] = wrong
                with self.assertRaises(ValueError):
                    s.control_report(scores, anchors(), "1" * 64)
        with self.assertRaises(ValueError):
            s.control_report({s.ANCHORS[0]: quality()}, anchors(), "1" * 64)

    def test_schema(self):
        frame = packet()
        c = cases()[0]
        ids = frame.tx.copy()
        ids[2] = 7
        obj = s.receipt(c, frame, ids, source(0), quality(), "1" * 64, "2" * 64)
        self.assertEqual(obj, dict(stage=87, lock_sha256="1" * 64, key=c["key"], image_index=0, role="generated",
                                   parents=["2" * 64], ids_sha256=s.ids_hash(ids), errors=1,
                                   source_sha256=source(0)["source_sha256"], score=quality(),
                                   score_sha256=sha256(s.encode(quality())).hexdigest()))
        bad = ids.copy()
        bad[-1] = 0
        for a, x, y in ((bad, source(0), quality()), (ids, source(1), quality()),
                        (ids.astype("i8"), source(0), quality()), (ids, source(0), dict(quality(), extra=1))):
            with self.assertRaises(ValueError):
                s.receipt(c, frame, a, x, y, "1" * 64, "2" * 64)

    def test_prefix_requires_both_snrs_all_seeds_no_gaps(self):
        grid = cases()
        ready = {c["key"] for c in grid}
        done = {c["key"] for c in grid[:120]}
        done.remove(grid[64]["key"])
        report = s.progress(grid, ready, done)
        self.assertEqual(report["trials"][1]["paired_image_prefix"], 10)
        self.assertEqual(report["trials"][1]["balanced_prefix"], 10)
        self.assertEqual(report["trials"][1]["by_snr"], {6: 60, 8: 59})
        self.assertEqual(report["trials"][2]["paired_image_prefix"], 0)
        self.assertEqual(report["pending_ready"], 1081)


class OfflineRun(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.out = self.tmp / "generations"
        self.out.mkdir()
        self.rows = cases()
        self.plan = dict(cases=self.rows)
        self.file = self.tmp / "plan.json"
        self.file.write_bytes(s.encode(self.plan))
        self.lock = dict(plan_sha256=s.sha(self.file), scorer_sha256=s.sha(Path(s.__file__)))
        self.grid = {c["stem"]: packet() for c in self.rows}
        self.setup = (self.plan, self.lock, {}, {i: source(i) for i in range(40)}, self.grid, anchors())
        self.model = Mock()
        self.model.score.side_effect = lambda *_: quality()
        self.build = Mock(return_value=self.model)
        for target, values in ((s, dict(LOCK=self.tmp / "lock.json", SCORES=self.tmp / "scores",
                                       CONTROLS=self.tmp / "controls.json", RUN=self.tmp,
                                       setup=Mock(return_value=self.setup))),
                               (s.job, dict(OUT=self.out, PLAN=self.file, verified_case=self.read)),
                               (s.metric, dict(Models=self.build))):
            ctx = patch.multiple(target, **values)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.stdout = redirect_stdout(StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)

    def read(self, path, c, pin, h):
        self.assertEqual(pin, self.lock["plan_sha256"])
        self.assertEqual(path.stem, c["key"])
        return json.loads(path.read_bytes()), s.sha(path)

    def emit(self, n):
        c = self.rows[n]
        path = self.out / (c["key"] + ".json")
        frame = self.grid[c["stem"]]
        ids = frame.tx.copy()
        ids[1] += c["seed"] - s.job.SEEDS[0]
        buf = BytesIO()
        np.savez_compressed(buf, ids=ids)
        raw = buf.getvalue()
        path.with_suffix(".npz").write_bytes(raw)
        data = dict(ids_sha256=s.ids_hash(ids), array_sha256=s.digest(raw), after=int((ids != frame.tx).sum()))
        path.write_bytes(s.encode(data))
        return path

    def test_verify_only_partial_then_resume(self):
        for n in range(6):
            self.emit(n)
        report = s.run(readonly=True)
        self.assertEqual(report["pending_ready"], 6)
        self.assertFalse(s.LOCK.exists())
        self.assertFalse(s.SCORES.exists())
        self.build.assert_not_called()
        report = s.run()
        self.assertEqual(report["trials"][1]["paired_image_prefix"], 1)
        self.assertEqual(report["scored"], 6)
        self.assertEqual(self.model.score.call_count, 5)  # Two controls and three unique ID vectors.
        self.assertEqual(len(list(s.SCORES.glob("*.json"))), 6)
        self.assertFalse((self.tmp / "stage87_t1_score_summary.json").exists())
        self.emit(242)
        self.emit(1199)
        self.assertEqual(s.run(readonly=True)["pending_ready"], 2)
        self.assertEqual(s.run()["scored"], 8)
        self.assertEqual(s.run(readonly=True)["pending_ready"], 0)
        self.assertEqual(self.build.call_count, 2)

    def test_calibration_rejected_before_any_prediction_scores(self):
        self.emit(1)
        self.model.score.side_effect = [quality(), dict(quality(), pixel_sha256="e" * 64)]
        with self.assertRaisesRegex(ValueError, "control"):
            s.run()
        self.assertFalse(s.CONTROLS.exists())
        self.assertFalse(list(s.SCORES.iterdir()))

    def test_follow_finds_new_receipt(self):
        self.emit(0)
        # Advance a synthetic monotonic clock and add a second receipt during sleep.
        now = [10]
        def sleep(_):
            self.emit(1)
            now[0] += 1
        with patch.object(s, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)):
            result = s.run(seconds=2)
        self.assertEqual(result["scored"], 2)

    def test_detect_tampered_score(self):
        self.emit(0)
        s.run()
        path = next(s.SCORES.glob("*.json"))
        original = path.read_bytes()
        for k, invalid in (("parents", []), ("errors", 11), ("stage", 86), ("role", "unanimous"),
                           ("lock_sha256", "1" * 64), ("score_sha256", "4" * 64)):
            with self.subTest(k=k):
                path.write_bytes(s.encode(dict(json.loads(original), **{k: invalid})))
                with self.assertRaises(ValueError):
                    s.run(readonly=True)
        self.assertEqual(self.build.call_count, 1)

    def test_changed_parent_rejected(self):
        path = self.emit(1)
        s.run()
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "receipt"):
            s.run(readonly=True)

    def test_complete_trial_summary(self):
        keys = {r["key"] for r in self.rows[:240]}
        pins = {key: "c" * 64 for key in keys}
        dest = self.tmp / "stage87_t1_score_summary.json"
        s.summary(1, keys, pins, "d" * 64, True)
        self.assertFalse(dest.exists())
        s.summary(1, keys, pins, "d" * 64, False)
        self.assertEqual(s.load(dest)["case_sha256"], pins)
        s.summary(1, keys, pins, "d" * 64, True)
        pins.pop(next(iter(pins)))
        with self.assertRaises(ValueError):
            s.summary(1, keys, pins, "d" * 64, True)


if __name__ == "__main__":
    unittest.main()
