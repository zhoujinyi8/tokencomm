"""Independent reconstruction of Stage 87 LPIPS estimates from released CSV.

No training, generation, evaluator, or report code is imported. Pair documents
authenticate the exported fields. Means and intervals below use the CSV values
and the frozen direct scores. Trial 0 is excluded from every follow-up contrast.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random

TRIALS = (1, 2, 3, 4, 0)
SEEDS = (20261124, 20261125, 20261126)
DB = (6, 8)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
PLAN = "a1e20579116eee01e3098843b195e9a3b0d9aa06e4834f6b9fd7c434f7848d3c"
DIRECT = "c28781251f012851236bd35748259af05de8e46099b93bef074e5496d3268bea"
BASE = ("key", "trial", "is_followup", "snr_db", "image_index", "local_label",
        "imagenet_id", "seed", "before", "direct_residual_ter")
FIELDS = ("lpips_normalized", "clip_clipped", "psnr_raw", "ter_af", "masked", "repaired",
          "spoiled", "steps", "after", "residual_ter", "unmasked_errors")
COLUMNS = set(BASE) | {a+"_"+m for a in ("crc", "oracle", "oracle_minus_crc") for m in FIELDS}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def avg(values):
    x = tuple(values)
    return math.fsum(x)/len(x)


def read_csv(path):
    grid = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        need(reader.fieldnames and len(reader.fieldnames) == len(COLUMNS)
             and set(reader.fieldnames) == COLUMNS, "unexpected CSV header")
        for row in reader:
            need(None not in row and None not in row.values(), "malformed CSV row")
            t, i, db, z = (int(row[k]) for k in ("trial", "image_index", "snr_db", "seed"))
            key = f"im{i:02d}_db{db}" + (f"_t{t}" if t else "") + f"_seed{z}_c1"
            need(row["key"] == key and (t, i, db, z) not in grid and
                 int(row["local_label"]) == i % 10 and int(row["imagenet_id"]) == LABELS[i % 10] and
                 int(row["is_followup"]) == int(t != 0), "invalid or duplicate CSV pair " + key)
            need(all(math.isfinite(float(row[k])) for k in COLUMNS-{"key"}), "non-finite CSV value")
            grid[t, i, db, z] = row
    n = len({i for t, i, db, z in grid})
    count = len({t for t, i, db, z in grid})
    need(1 <= count <= 5 and n in ((10, 20, 30, 40) if count == 1 else (40,)) and
         set(grid) == set(product(TRIALS[:count], range(n), DB, SEEDS)), "CSV coverage")
    return grid, n, count


def continuity(current, previous):
    old, _, _ = read_csv(previous)
    for coord, row in old.items():
        need(current.get(coord) == row, "previous CSV changed " + row["key"])
    return len(old)


def verify_row(row, pair):
    key = row["key"]
    need(all(int(row[k]) == pair[k] for k in ("image_index", "seed", "trial", "snr_db", "before"))
         and pair["stem"] == key.split("_seed")[0] and row["key"] == pair["key"], "source pair " + key)
    need(float(row["direct_residual_ter"]) == pair["before"]/256, "direct TER " + key)
    for arm in ("crc", "oracle"):
        source = pair[arm]
        for field in FIELDS:
            if field == "residual_ter":
                expected = source["after"]/256
            elif field == "unmasked_errors":
                expected = 256*source["ter_af"] - source["masked"] + source["after"]
                need(expected == int(expected) and 0 <= expected <= pair["before"]
                     and (not expected or arm == "crc"), "unmasked errors " + key)
            else:
                expected = source[field]
            need(float(row[arm+"_"+field]) == expected, f"source mismatch {key} {arm} {field}")
    for field in FIELDS:
        delta = float(row["oracle_"+field])-float(row["crc_"+field])
        need(delta == float(row["oracle_minus_crc_"+field]), f"exported difference {key} {field}")


def unique(items):
    obj = dict(items)
    need(len(obj) == len(items), "duplicate JSON member")
    return obj


def bind(grid, folder, count, results, comparison):
    raw = (folder/"stage87_analysis_plan.json").read_bytes()
    need(sha256(raw).hexdigest() == PLAN and PLAN in results, "analysis plan")
    raw = (folder/"stage85_scores.json").read_bytes()
    need(sha256(raw).hexdigest() == DIRECT and DIRECT in comparison, "direct score source")
    direct = json.loads(raw, object_pairs_hook=unique)["records"]
    seen, lpips = set(), {}
    for t in TRIALS[:count]:
        path = folder/f"stage87_t{t}_paired.json"
        raw = path.read_bytes()
        need(f"{path.name} SHA-256 `{sha256(raw).hexdigest()}`" in results, "report pair digest")
        doc = json.loads(raw, object_pairs_hook=unique)
        need(doc["stage"] == 87 and doc["trial"] == t and doc["analysis_plan_sha256"] == PLAN,
             "pair document")
        for pair in doc["rows"]:
            coord = (t, pair["image_index"], pair["snr_db"], pair["seed"])
            need(coord in grid and coord not in seen, "unexpected source pair")
            seen.add(coord)
            verify_row(grid[coord], pair)
            if t:
                source = direct[pair["stem"]]
                need(source["phy_sha256"] == pair["phy_sha256"] and source["errors"] == pair["before"]
                     and source["role"] == "direct" and source["trial"] == t and
                     source["image_index"] == coord[1] and source["snr_db"] == coord[2], "direct pairing")
                lpips[coord[:3]] = source["score"]["lpips_normalized"]
    need(seen == set(grid), "missing source pair")
    return lpips


def bootstrap(effects, n):
    """Compute weighted resample means from multiplicities, always pairing all columns."""
    if n == 10:
        return {key: None for key in effects}
    rng = random.Random(8406)
    ranks = n//10
    series = {key: [] for key in effects}
    for _ in range(20000):
        counts = [0]*n
        for _ in range(ranks):
            for label in range(10):
                counts[10*rng.randrange(ranks)+label] += 1
        selected = [(i, k) for i, k in enumerate(counts) if k]
        for key, values in effects.items():
            series[key].append(math.fsum(values[i]*k for i, k in selected)/n)
    # Linear 2.5th and 97.5th percentiles at ranks 499.975 and 19499.025 (zero-based).
    bounds = {}
    for key, draws in series.items():
        draws.sort()
        bounds[key] = (0.025*draws[499] + 0.975*draws[500], 0.975*draws[19499] + 0.025*draws[19500])
    return bounds


def estimates(grid, n, trials, direct):
    means, changes, grouped = {}, {}, {}
    for db in DB:
        # Each row of this matrix is one paired image. Direct decoding occurs once per frame.
        scores = {}
        for i, t, z in product(range(n), trials, SEEDS):
            row = grid[t, i, db, z]
            scores[i, t, z] = (float(row["crc_lpips_normalized"]), float(row["oracle_lpips_normalized"]))
        crc, oracle, received = [], [], []
        for i in range(n):
            crc.append(avg(scores[i, t, z][0] for t, z in product(trials, SEEDS)))
            oracle.append(avg(scores[i, t, z][1] for t, z in product(trials, SEEDS)))
            received.append(avg(direct[t, i, db] for t in trials))
        means[db] = (avg(crc), avg(oracle), avg(received))
        changes[db, "mask"] = [avg(scores[i, t, z][1] - scores[i, t, z][0]
                                    for t, z in product(trials, SEEDS)) for i in range(n)]
        for j, name in enumerate(("crc", "oracle")):
            changes[db, name] = [avg(avg(scores[i, t, z][j] for z in SEEDS) - direct[t, i, db]
                                     for t in trials) for i in range(n)]
        for t in trials:
            for z in SEEDS:
                grouped[db, t, z] = (avg(scores[i, t, z][1]-scores[i, t, z][0] for i in range(n)),
                                     avg(scores[i, t, z][1]-direct[t, i, db] for i in range(n)))
    return means, changes, grouped

def report_rows(text):
    section = ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        if line.startswith("|") and line.endswith("|"):
            yield section, [x.strip() for x in line[1:-1].split("|")]


def display(delta, interval):
    result = f"{avg(delta):+.5f}"
    if interval is not None:
        result += f" [{interval[0]:+.5f}, {interval[1]:+.5f}]"
    return result


def check_tables(results, comparison, grid, n, count, means, changes, groups, bounds):
    trials = TRIALS[:min(count, 4)]
    main_rows = list(report_rows(results))
    direct_rows = list(report_rows(comparison))
    for db in DB:
        label = f"{db} dB"
        crc, oracle, direct = means[db]
        delta = changes[db, "mask"]
        wins, ties = sum(x < 0 for x in delta), delta.count(0)
        primary = [label, f"{crc:.5f}", f"{oracle:.5f}", display(delta, bounds[db, "mask"]),
                   f"{wins}/{n}", str(ties), str(n-wins-ties)]
        need([r for _, r in main_rows if len(r) == 7 and r[0] == label] == [primary],
             "primary LPIPS " + label)
        extra = [f"{direct:.5f}", f"{crc:.5f}", display(changes[db, "crc"], bounds[db, "crc"]),
                 f"{oracle:.5f}", display(changes[db, "oracle"], bounds[db, "oracle"]),
                 f"{sum(x < 0 for x in changes[db, 'oracle'])}/{n}"]
        need([r[1:] for section, r in direct_rows if section == label and r[0] == "LPIPS ↓"] == [extra],
             "versus direct LPIPS " + label)
        expect = []
        if count == 5:
            ref = [grid[0, i, db, z] for i, z in product(range(n), SEEDS)]
            a = avg(float(row["crc_lpips_normalized"]) for row in ref)
            b = avg(float(row["oracle_lpips_normalized"]) for row in ref)
            expect.append([label, "LPIPS ↓", f"{a:.5f}", f"{b:.5f}", f"{b-a:+.5f}"])
        need([r for _, r in main_rows if r[:2] == [label, "LPIPS ↓"]] == expect, "reference LPIPS")
    required = []
    for name, values in (("追加接收", trials), ("模型种子", SEEDS)):
        for value in values:
            deltas = [avg(groups[db, t, z][0] for t, z in product(trials, SEEDS)
                          if (t if name == "追加接收" else z) == value) for db in DB]
            required.append([name, str(value), *(f"{x:+.5f}" for x in deltas)])
    actual = [r for _, r in main_rows if r[0] in ("追加接收", "模型种子")]
    need(sorted(actual) == sorted(required), "trial or seed LPIPS")
    blocks = [[f"{db} dB", str(t), str(z), f"{mask:+.5f}", f"{vs_direct:+.5f}"]
              for (db, t, z), (mask, vs_direct) in groups.items()]
    need(sorted(r for _, r in direct_rows if r[0] in ("6 dB", "8 dB")) == sorted(blocks),
         "trial by seed LPIPS")


def verify(reports, through, evidence, previous_csv=()):
    need(type(through) is int and 1 <= through <= 5, "through 1 to 5")
    reports, folder = Path(reports), Path(evidence)
    stem = f"TokCom_stage87_n{through}_"
    grid, n, count = read_csv(reports/(stem+"pairs.csv"))
    need(count == through, "wrong trial count")
    if isinstance(previous_csv, (Path, str)):
        previous_csv = [previous_csv]
    previous = sum(continuity(grid, path) for path in previous_csv)
    results = (reports/(stem+"results.md")).read_text(encoding="utf-8-sig")
    comparison = (reports/(stem+"direct.md")).read_text(encoding="utf-8-sig")
    direct = bind(grid, folder, count, results, comparison)
    trials = TRIALS[:min(count, 4)]
    means, changes, grouped = estimates(grid, n, trials, direct)
    bounds = bootstrap(changes, n)
    check_tables(results, comparison, grid, n, count, means, changes, grouped, bounds)
    return dict(images=n, followup_pairs=n*6*len(trials), reference_pairs=240 if count == 5 else 0,
                previous_rows=previous, contrasts={k: (avg(x), bounds[k]) for k, x in changes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--previous-csv", type=Path, action="append", default=[],
                        help="Repeat for each earlier prefix or completed report to compare.")
    args = parser.parse_args()
    summary = verify(args.reports, args.through, args.evidence, args.previous_csv)
    for db in DB:
        for name in ("mask", "crc", "oracle"):
            label = {"mask": "oracle-CRC", "crc": "CRC-direct", "oracle": "oracle-direct"}[name]
            estimate, interval = summary["contrasts"][db, name]
            print(f"{db} dB LPIPS {label} {display([estimate], interval)}")
    print(f"Verified independent stage87 CSV through {args.through}: {summary['images']} images, "
          f"{summary['followup_pairs']} follow-up pairs, {summary['reference_pairs']} reference pairs, "
          f"{summary['previous_rows']} previous CSV rows matched.")


if __name__ == "__main__":
    main()
