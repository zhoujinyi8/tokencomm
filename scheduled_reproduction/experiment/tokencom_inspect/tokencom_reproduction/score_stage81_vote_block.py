"""Re-score one subsequent reception trial with the unchanged unanimous rule.

Run audit_stage81_block.py --trial T --tokens-only first. Use --check-inputs
for an asset / token audit without loading models and --verify-only to compare
all forty saved rows against the trial's private metric cache without inference.
Only trials 2, 3 and 4 are eligible. No stage80, stage81 or trials 0/1 outputs
are updated. These ten development images are shared across the trials.
"""
import argparse
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import audit_stage81_block as block
import score_stage81 as s
import score_stage81_unanimous as receiver
from verify_multiseed import SEEDS, SNRS, stem
from verify_stage81_prefix import PLAN, SCORE_LOCK


RUN = s.RUN
TRIALS = (2, 3, 4)
RECEIVER = "c408bfeb9c256b08044c4d9b812da7122fd0e460819101e45e5abf7fb6142c9c"
FOLLOWUP = "45dc4d961ea62c0ca5351692a752b0439aa8c47080c74a22f636cc170940336a"
SCORE_FIELDS = ("ids_sha256", "pixel_sha256", "source_sha256", "cache_sha256",
                "psnr_raw", "lpips_normalized", "clip_clipped")


def paths(trial):
    s.check(type(trial) is int and trial in TRIALS, "expected a follow-up trial (2, 3 or 4)")
    tag = f"stage81_trial{trial}"
    prefix = tag + "_unanimous"
    return SimpleNamespace(audit=RUN / (tag + "_token_audit.json"),
                           score_lock=RUN / (prefix + "_lock.json"),
                           score_cache=RUN / (prefix + "_cache"),
                           target=RUN / (prefix + "_scores.json"))


def config(trial, audit_sha):
    plan = s.load(RUN / "stage81_unanimous_followup_plan.json", FOLLOWUP)
    s.check(plan["follow_up_trials"] == list(TRIALS) and trial in TRIALS
            and plan["images"] == list(range(10)) and plan["snr_db"] == SNRS
            and plan["seeds"] == SEEDS and plan["arms"] == list(receiver.ARMS), "follow-up grid")
    s.check(s.sha(Path(receiver.__file__)) == RECEIVER, "unanimous receiver changed")
    return dict(rule="unanimous", trials=[trial], plan_sha256=PLAN, score_lock_sha256=SCORE_LOCK,
                runner_sha256=s.sha(Path(__file__)), receiver_sha256=RECEIVER,
                followup_plan_sha256=FOLLOWUP, token_audit_sha256=audit_sha)


def candidates(trial, cases, histories, audit):
    """Recompute this block's token audit, including all first-seed controls."""
    selected = block.select_trial(cases, trial)
    s.check(set(audit["case_sha256"]) == {c["key"] for _, c in selected}, "audit key coverage")
    parent = s.load(RUN / "stage80_token_audit.json", receiver.AUDITS[80])["case_sha256"]
    sources, previous = {}, {}
    for _, c in selected:
        k = c["stem"]
        h = histories[k]
        s.check(h["image_index"] == c["image_index"] and h["source_sha256"] == c["image_sha256"],
                "image mismatch")
        if k not in sources:
            sources[k] = dict(rx=block.a.tokens(h["rx"]), tx=block.a.tokens(h["tx"]),
                              reference=block.a.tokens(h["historical"]), mask=tuple(h["mask"].tolist()))
        src = sources[k]
        y = block.a.tokens(receiver.generated(c, 80, parent))
        previous[c["key"]] = (y, block.a.recount(src["tx"], src["rx"], src["mask"], y))
    expected = block.token_receipt(cases, trial, sources, previous)
    s.check(expected == audit, "trial audit changed")
    # Re-open with pinned receipt and ID hashes before voting.
    return {"absent": {c["key"]: receiver.generated(c, 81, audit["case_sha256"]) for _, c in selected},
            "supplied": {k: np.asarray(v[0], dtype="<i4") for k, v in previous.items()}}


def build(trial, histories, grids):
    """Choose from RX and three same-arm candidates. TX is used only afterwards."""
    for snr, i, arm in product(SNRS, range(10), receiver.ARMS):
        key = stem(snr, i, trial)
        h = histories[key]
        votes = [grids[arm][f"{key}_seed{z}"] for z in SEEDS]
        out, accepted = receiver.select(h["rx"], h["mask"], votes)
        before, after = h["rx"] != h["tx"], out != h["tx"]
        row = dict(snr_db=snr, trial=trial, image_index=i, arm=arm, rule="unanimous",
                   masked=int(h["mask"].sum()), accepted=accepted, before=int(before.sum()),
                   after=int(after.sum()), repaired=int((before & ~after).sum()), spoiled=int((~before & after).sum()))
        s.check(row["after"] == row["before"] - row["repaired"] + row["spoiled"] and
                row["repaired"] + row["spoiled"] <= accepted <= row["masked"], "vote balance")
        yield row, h, out


def check_lock(loc, settings):
    # The public verifier reconstructs the exact bytes of this config.
    data = json.dumps(settings, indent=2, allow_nan=False).encode()
    s.check(loc.score_lock.read_bytes() == data, "changed unanimous lock")


def score(planned, loc, settings, files, verify_only):
    s.check(len(planned) == 40, "incomplete vote block")
    if not verify_only:
        if not loc.score_lock.exists():
            s.check(not loc.target.exists() and not loc.score_cache.exists(), "missing lock on prior run")
            s.save(loc.score_lock, settings)
        check_lock(loc, settings)
        loc.score_cache.mkdir(exist_ok=True)
    check_lock(loc, settings)
    scorer = s.Scorer(loc, files, verify_only)
    rows = []
    for row, history, ids in planned:
        result = scorer.get(history, ids)
        s.check(result["ids_sha256"] == s.ids_hash(ids) and result["source_sha256"] == history["source_sha256"],
                "score not bound to candidate and source")
        rows.append(dict(row, **{k: result[k] for k in SCORE_FIELDS}))
        print("Unanimous", len(rows), "/40", row["trial"], row["snr_db"], row["image_index"], row["arm"],
              flush=True)
    check_lock(loc, settings)
    s.check(s.sha(loc.audit) == settings["token_audit_sha256"] and
            s.sha(s.Locations(81).score_lock) == SCORE_LOCK and
            config(settings["trials"][0], settings["token_audit_sha256"]) == settings, "changed inputs")
    output = dict(settings, rows=rows)
    if not verify_only and not loc.target.exists():
        s.save(loc.target, output)
    s.check(s.load(loc.target) == output, "changed vote scores")
    print("Verified 40 scores,", len(scorer.entries), "distinct image and ID pairs.")


def run(trial, check_inputs=False, verify_only=False):
    s.check(not (check_inputs and verify_only), "choose one read-only mode")
    loc = paths(trial)
    audit = s.verified(loc.audit)
    settings = config(trial, s.digest(audit))
    base = s.Locations(81)
    cases, histories, files, identity = s.prepare(base)
    s.check(s.load(base.score_lock, SCORE_LOCK) == identity and s.sha(base.plan) == PLAN, "primary inputs")
    grids = candidates(trial, cases, histories, json.loads(audit))
    planned = list(build(trial, histories, grids))
    s.check(len(planned) == 40, "missing vote output")
    if loc.score_lock.exists():
        check_lock(loc, settings)
    print(f"Trial {trial}: verified 120 candidates for 40 unanimous outputs on 20 receptions.", flush=True)
    if not check_inputs:
        score(planned, loc, settings, files, verify_only)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", required=True, type=int, choices=TRIALS)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    run(**vars(cli.parse_args()))
