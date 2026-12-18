"""Synthetic CSV, report and evidence checks. No original analysis code is imported."""
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_stage87_csv as v


def export(row):
    item = {k: row[k] for k in ("key", "trial", "image_index", "snr_db", "seed", "before")}
    label = row["image_index"] % 10
    item.update(is_followup=int(row["trial"] != 0), local_label=label, imagenet_id=v.LABELS[label],
                direct_residual_ter=row["before"]/256)
    for name in ("crc", "oracle"):
        for field, value in row[name].items():
            item[name+"_"+field] = value
        item[name+"_residual_ter"] = row[name]["after"]/256
        item[name+"_unmasked_errors"] = 0
    for field in v.FIELDS:
        item["oracle_minus_crc_"+field] = item["oracle_"+field] - item["crc_"+field]
    return item


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def synthetic(root, n=10, count=1):
    """The two SNRs have opposite paired signs. Trial zero reverses their interpretation."""
    stem = f"TokCom_stage87_n{count}_"
    primary, comparison, rows, scores = [], [], [], {}
    plan = b"{}"
    plan_hash = sha256(plan).hexdigest()
    (root/"stage87_analysis_plan.json").write_bytes(plan)
    primary.append(plan_hash)
    trials = v.TRIALS[:count]
    for t in trials:
        document = dict(trial=t, stage=87, analysis_plan_sha256=plan_hash, rows=[])
        for i, db, seed in product(range(n), v.DB, v.SEEDS):
            frame = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "")
            key = f"{frame}_seed{seed}_c1"
            phy = sha256(frame.encode()).hexdigest()
            crc = dict(after=4, masked=8, ter_af=4/256, repaired=1, spoiled=2, steps=4,
                       psnr_raw=15, clip_clipped=0.5, lpips_normalized=0.375 if db == 6 else 0.125)
            oracle = dict(after=1, masked=4, ter_af=3/256, repaired=2, spoiled=0, steps=3,
                          psnr_raw=17, clip_clipped=0.625, lpips_normalized=0.25 if t else 0.625)
            row = dict(trial=t, image_index=i, snr_db=db, seed=seed, before=3, key=key, stem=frame,
                       phy_sha256=phy, crc=crc, oracle=oracle)
            if t:
                scores[frame] = dict(phy_sha256=phy, trial=t, image_index=i, snr_db=db, role="direct",
                                     errors=3, score=dict(lpips_normalized=0.3125 if db == 6 else 0.1875))
            document["rows"].append(row)
            rows.append(export(row))
        filename = f"stage87_t{t}_paired.json"
        raw = json.dumps(document).encode()
        (root/filename).write_bytes(raw)
        primary.append(f"{filename} SHA-256 `{sha256(raw).hexdigest()}`")
    scores_raw = json.dumps({"records": scores}).encode()
    direct_hash = sha256(scores_raw).hexdigest()
    (root/"stage85_scores.json").write_bytes(scores_raw)
    comparison.append(direct_hash)

    def effect(value):
        return value + (f" [{value}, {value}]" if n > 10 else "")

    for db, base, direct, mask, c, o, win in (
            (6, "0.37500", "0.31250", "-0.12500", "+0.06250", "-0.06250", n),
            (8, "0.12500", "0.18750", "+0.12500", "-0.06250", "+0.06250", 0)):
        primary.append(f"| {db} dB | {base} | 0.25000 | {effect(mask)} | {win}/{n} | 0 | {n-win} |")
        comparison += [f"## {db} dB",
                       f"| LPIPS ↓ | {direct} | {base} | {effect(c)} | 0.25000 | {effect(o)} | {win}/{n} |"]
        if 0 in trials:
            delta = "+0.25000" if db == 6 else "+0.50000"
            primary.append(f"| {db} dB | LPIPS ↓ | {base} | 0.62500 | {delta} |")
        for t, z in product(filter(bool, trials), v.SEEDS):
            comparison.append(f"| {db} dB | {t} | {z} | {mask} | {o} |")
    for t in filter(bool, trials):
        primary.append(f"| 追加接收 | {t} | -0.12500 | +0.12500 |")
    for z in v.SEEDS:
        primary.append(f"| 模型种子 | {z} | -0.12500 | +0.12500 |")
    write_csv(root/(stem+"pairs.csv"), rows)
    (root/(stem+"results.md")).write_text("\n".join(primary), encoding="utf-8")
    (root/(stem+"direct.md")).write_text("\n".join(comparison), encoding="utf-8")
    return plan_hash, direct_hash, rows


class IndependentCSVTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root/"TokCom_stage87_n1_pairs.csv"
        self.setup_case()

    def setup_case(self, n=10, count=1):
        plan, direct, self.rows = synthetic(self.root, n, count)
        patcher = patch.multiple(v, PLAN=plan, DIRECT=direct)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_end_to_end_no_interval(self):
        args = ["verify", "--reports", str(self.root), "--through", "1", "--evidence", str(self.root)]
        output = StringIO()
        with patch("sys.argv", args), redirect_stdout(output):
            v.main()
        self.assertIn("6 dB LPIPS oracle-direct -0.06250\n", output.getvalue())
        self.assertIn("8 dB LPIPS oracle-direct +0.06250\n", output.getvalue())
        self.assertIn("10 images, 60 follow-up pairs, 0 reference pairs", output.getvalue())

    def test_full_grid_excludes_trial_zero_and_checks_prefix(self):
        self.setup_case(40, 5)
        # All contrasts are constant. A separate test covers the random intervals.
        with patch.object(v, "bootstrap", side_effect=lambda x, n: {k: (r[0], r[0]) for k, r in x.items()}):
            out = v.verify(self.root, 5, self.root, [self.csv])
        self.assertEqual((out["images"], out["followup_pairs"], out["reference_pairs"]), (40, 960, 240))
        self.assertEqual(out["contrasts"][6, "mask"][0], -0.125)
        self.assertEqual(out["previous_rows"], 60)

    def test_real_bootstrap_strata_index_pairing(self):
        a = [0]*10 + [1]*10
        b = [j % 10 for j in range(20)]
        ci = v.bootstrap({"a": a, "b": b, "c": [-2*x for x in a]}, 20)
        self.assertAlmostEqual(ci["a"][0], 0.3)
        self.assertAlmostEqual(ci["a"][1], 0.7)
        self.assertAlmostEqual(ci["c"][0], -1.4)
        self.assertAlmostEqual(ci["c"][1], -0.6)
        for bound in ci["b"]:
            self.assertAlmostEqual(bound, 4.5)

    def test_duplicate_and_missing_pair(self):
        for rows in (self.rows[:-1], self.rows[:-1]+[self.rows[0]]):
            write_csv(self.csv, rows)
            with self.assertRaises(ValueError):
                v.read_csv(self.csv)

    def test_nonfinite_and_wrong_label(self):
        for key, value in (("oracle_lpips_normalized", "inf"), ("local_label", 6), ("is_followup", 0)):
            rows = [dict(self.rows[0], **{key: value})] + self.rows[1:]
            write_csv(self.csv, rows)
            with self.assertRaises(ValueError):
                v.read_csv(self.csv)

    def test_delta_or_raw_ter_drift(self):
        for key in ("oracle_minus_crc_lpips_normalized", "crc_residual_ter", "direct_residual_ter"):
            write_csv(self.csv, [dict(self.rows[0], **{key: 0.75})] + self.rows[1:])
            with self.assertRaises(ValueError):
                v.verify(self.root, 1, self.root)

    def test_changed_evidence(self):
        path = self.root/"stage87_t1_paired.json"
        path.write_bytes(path.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "pair digest"):
            v.verify(self.root, 1, self.root)

    def test_changed_direct_scores(self):
        (self.root/"stage85_scores.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "direct score"):
            v.verify(self.root, 1, self.root)

    def test_different_prior_rows(self):
        old = self.root/"earlier.csv"
        write_csv(old, self.rows[::-1])
        grid = v.read_csv(self.csv)[0]
        self.assertEqual(v.continuity(grid, old), 60)
        self.rows[0]["oracle_spoiled"] += 1
        write_csv(old, self.rows)
        with self.assertRaisesRegex(ValueError, "previous CSV"):
            v.continuity(grid, old)

    def test_changed_primary_interval(self):
        self.setup_case(20, 1)
        path = self.root/"TokCom_stage87_n1_results.md"
        path.write_text(path.read_text(encoding="utf-8").replace("[-0.12500,", "[-0.12000,"), encoding="utf-8")
        with patch.object(v, "bootstrap", side_effect=lambda x, n: {k: (r[0], r[0]) for k, r in x.items()}):
            with self.assertRaisesRegex(ValueError, "primary"):
                v.verify(self.root, 1, self.root)

    def test_reversed_direct_direction(self):
        path = self.root/"TokCom_stage87_n1_direct.md"
        path.write_text(path.read_text(encoding="utf-8").replace("-0.06250", "+0.06250"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "versus direct"):
            v.verify(self.root, 1, self.root)

    def test_changed_seed_or_cross_cell(self):
        for suffix in ("results", "direct"):
            path = self.root/f"TokCom_stage87_n1_{suffix}.md"
            data = path.read_text(encoding="utf-8")
            path.write_text(data.replace("20261125 | -0.12500", "20261125 | -0.12501"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed LPIPS"):
                v.verify(self.root, 1, self.root)
            path.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
