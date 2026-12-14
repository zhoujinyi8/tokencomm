"""Exploratory image scoring of unanimous three-seed replacement.

Only masked positions where all three candidates match are accepted. All other
positions retain their received ID. The transmitter truth is used only for the
error audit after choosing the output. Reuse the frozen metric implementation
and a separate cache. Do not add rows to the primary stage81 experiment.
"""
import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import score_stage81 as s
from verify_stage81_prefix import PLAN, SCORE_LOCK
from verify_multiseed import SEEDS, SNRS, stem

RUN = s.RUN
TRIALS = [0, 1]
ARMS = {"absent": 81, "supplied": 80}
AUDITS = {
    80: "e79e02bf2ce080a5f2ada54b218e339400202d4430c731c3e5b41e7cfe1549e8",
    0: "80e6a37f04cf3132bc52c2f9f81ac70f421c9406f742954d79bff57a9ab4625b",
    1: "e48ef1981e5fc15b8313f86b5797392e1e48a0542ecfac83ae4b657fab982b93",
}


def select(rx, mask, candidates):
    s.ids_hash(rx)
    s.check(len(candidates) == 3 and mask.dtype == np.bool_ and mask.shape == (256,), "seed or mask")
    for candidate in candidates:
        s.ids_hash(candidate)
        s.check(np.array_equal(candidate[~mask], rx[~mask]), "unmasked candidate edit")
    a, b, c = candidates
    use = mask & (a == b) & (a == c)
    return np.where(use, a, rx).astype("<i4"), int(use.sum())


def generated(case, stage, table):
    key = case["key"]
    p = RUN / f"stage{stage}_cases" / (key+".json")
    r = s.load(p, table[key])
    s.check(all(r[k] == v for k, v in case.items()), "case identity")
    s.check(r["plan_sha256"] == (PLAN if stage == 81 else s.PLAN80), "plan identity")
    ids = s.arrays(p.with_suffix(".npz"), r["array_sha256"])["ids"]
    s.check(s.ids_hash(ids) == r["ids_sha256"], "candidate hash")
    return ids


def build(cases, histories):
    index = {c["key"]: c for c in cases}
    audits = {t: s.load(RUN / f"stage81_trial{t}_token_audit.json", AUDITS[t])["case_sha256"] for t in TRIALS}
    parent = s.load(RUN / "stage80_token_audit.json", AUDITS[80])["case_sha256"]
    for snr, t, i, arm in product(SNRS, TRIALS, range(10), ARMS):
        key = stem(snr, i, t)
        h = histories[key]
        table = parent if arm == "supplied" else audits[t]
        inputs = [generated(index[f"{key}_seed{seed}"], ARMS[arm], table) for seed in SEEDS]
        out, accepted = select(h["rx"], h["mask"], inputs)
        before, after = h["rx"] != h["tx"], out != h["tx"]
        row = dict(snr_db=snr, trial=t, image_index=i, arm=arm, rule="unanimous",
                   masked=int(h["mask"].sum()), accepted=accepted, before=int(before.sum()),
                   after=int(after.sum()), repaired=int((before & ~after).sum()), spoiled=int((~before & after).sum()))
        s.check(row["after"] == row["before"] - row["repaired"] + row["spoiled"], "error balance")
        yield row, h, out


def run(verify_only=False, check_inputs=False):
    loc = s.Locations(81)
    cases, histories, files, identity = s.prepare(loc)
    s.check(s.load(loc.score_lock, SCORE_LOCK) == identity and s.sha(loc.plan) == PLAN, "frozen inputs")
    planned = list(build(cases, histories))
    s.check(len(planned) == 80, "incomplete panel")
    print("Verified 240 candidates for 80 unanimous outputs on 40 receptions.", flush=True)
    if check_inputs:
        return
    target = RUN / "stage81_unanimous_scores.json"
    lock = RUN / "stage81_unanimous_lock.json"
    cache = RUN / "stage81_unanimous_cache"
    config = dict(rule="unanimous", trials=TRIALS, plan_sha256=PLAN, score_lock_sha256=SCORE_LOCK,
                  runner_sha256=s.sha(Path(__file__)))
    if not verify_only:
        cache.mkdir(exist_ok=True)
        if not lock.exists():
            s.save(lock, config)
    s.check(s.load(lock) == config, "unanimous configuration changed")
    isolated = SimpleNamespace(score_lock=lock, score_cache=cache)
    scorer = s.Scorer(isolated, files, verify_only)
    rows = []
    for row, h, ids in planned:
        score = scorer.get(h, ids)
        s.check(score["ids_sha256"] == s.ids_hash(ids) and score["source_sha256"] == h["source_sha256"],
                "score identity")
        rows.append(dict(row, **{k: score[k] for k in (
            "ids_sha256", "pixel_sha256", "source_sha256", "cache_sha256", "psnr_raw",
            "lpips_normalized", "clip_clipped")}))
        print("Unanimous", len(rows), "/80", row["snr_db"], row["trial"], row["image_index"], row["arm"], flush=True)
    s.check(s.load(lock) == config and s.sha(loc.score_lock) == SCORE_LOCK, "configuration changed")
    result = dict(config, rows=rows)
    if not verify_only and not target.exists():
        s.save(target, result)
    s.check(s.load(target) == result, "published scores changed")
    print("Verified all 80 rows,", len(scorer.entries), "distinct image and ID pairs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
