"""Stage 87 offline true-packet mask scores for the frozen 40-image panel.

Default scores every ready generation. --follow --seconds X scans all five
draws until the time budget expires or all 1200 scores exist. --verify-only
validates a partial or complete panel without writing or loading a model.
--check-inputs also performs the read-only checks. A generated result needs
its own score even when another seed produced identical IDs. No voting.
"""
import argparse
from collections import Counter
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

import run_stage87_masks as job
import score_stage79 as metric
import score_stage85 as direct
import verify_stage86_complete as prior
from score_stage79 import ROOT, RUN, SRC, arrays, digest, ids_hash, load, sha, verified
from score_stage85 import encode, ensure

LOCK = RUN / "stage87_score_lock.json"
SCORES = RUN / "stage87_scores"
CONTROLS = RUN / "stage87_score_controls.json"
LOCK86 = "df9c6d6abae08fdfa13eb7bf9a2480a22eb4bc75f5ae5d5f8a49cb0444ca9406"
ANCHORS = ("im00_db6_t1", "im00_db8_t1")


def require(ok, reason):
    if not ok:
        raise ValueError("Stage87: " + str(reason))


def public_inputs():
    """Verify all public CRC scores, generations, masks, source pins and direct scores."""
    prior.verify(RUN)
    old = load(RUN / "stage84_score_lock.json", direct.PIN84)
    parent = load(RUN / "stage86_score_lock.json", LOCK86)
    preceding = load(direct.LOCK, parent["stage85_score_lock_sha256"])
    plan = load(job.follow.PLAN, parent["plan_sha256"])
    reference = load(direct.SUMMARY, parent["stage85_scores_sha256"])
    require(parent["threads"] == old["threads"] == metric.THREADS == 4 and
            old["convention"] == preceding["convention"] == parent["convention"], "metric convention")
    for n, item in ((79, old["stage79_scorer_sha256"]), (84, old["scorer_sha256"]),
                    (85, preceding["scorer_sha256"]), (86, parent["scorer_sha256"])):
        require(sha(ROOT / f"score_stage{n}.py") == item, f"changed stage {n} scorer")
    require(old["stage79_scorer_sha256"] == preceding["stage79_scorer_sha256"]
            and preceding["stage84_score_lock_sha256"] == direct.PIN84
            and parent["stage84_scorer_sha256"] == old["scorer_sha256"]
            and reference["lock_sha256"] == parent["stage85_score_lock_sha256"]
            and len(reference["records"]) == 320, "score provenance")
    versions = {name: importlib.metadata.version(name) for name in old["packages"]}
    require(versions == old["packages"], "scoring package versions " + repr(versions))
    for name, pin in plan["author_source_sha256"].items():
        require(sha(SRC / name) == pin, name)
    return old, parent, plan, reference


def model_files(old, plan):
    cache = Path.home() / ".cache"
    files = dict(vq=ROOT / "pretrained/official_tokcom/last.ckpt",
                 lpips=Path(importlib.util.find_spec("lpips").origin).parent / "weights/v0.1/alex.pth",
                 clip=cache / "clip/ViT-B-32.pt", alex=cache / "torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
    require({k: sha(path) for k, path in files.items()} == old["weight_sha256"], "scoring weights")
    for name, pin in plan["weights"].items():
        path = ROOT / name
        require((old["weight_sha256"]["vq"] if path == files["vq"] else sha(path)) == pin, name)
    return files


def sources_and_frames(plan, old, parent, reference):
    images = load(RUN / "stage84_images.json", direct.IMAGES)
    require(plan["images_sha256"] == direct.IMAGES and images["tokens_sha256"] == plan["tokens_sha256"]
            and images["val_sha256"] == old["validation_manifest_sha256"], "source manifest")
    tokens = arrays(RUN / "stage84_tokens.npz", images["tokens_sha256"])["tokens"]
    require(tokens.shape == (40, 256) and tokens.dtype == np.dtype("<i4"), "transmitter grid")
    data = ROOT / "data/imagenette_stage5"
    listing = [json.loads(line) for line in verified(data / "val.jsonl", images["val_sha256"]).splitlines()]
    sources = {}
    for i, row in enumerate(images["rows"]):
        rec = listing[row["source_index"]]
        path = data / rec["image"]
        require(i == row["image_index"] and row["label"] == rec["label"] == i % 10
                and row["image_sha256"] == rec["sha256"] == sha(path)
                and ids_hash(tokens[i]) == row["ids_sha256"], f"source {i}")
        sources[i] = dict(image_index=i, image=path, source_sha256=row["image_sha256"])
    rows = load(job.base.PHY, parent["stage84_phy_sha256"])["rows"]
    rows += load(job.follow.PHY, parent["phy_manifest_sha256"])["rows"]
    links = {r["stem"]: r for r in rows}
    frames = {}
    for c in plan["cases"]:
        i, stem = c["image_index"], c["stem"]
        row = links[stem]
        require(c["image_sha256"] == sources[i]["source_sha256"] == row["image_sha256"] and
                c["phy_sha256"] == row["phy_sha256"] and c["oracle_bits"] == row["oracle_bits"]
                and c["class_mode"] == 1, "coordinate " + c["key"])
        if stem not in frames:
            h = job.frame(c)
            require(np.array_equal(h.tx, tokens[i]) and ids_hash(h.rx) == row["rx_sha256"] and
                    np.packbits(h.tx != h.rx).tobytes().hex() == row["before_bits"], "frame " + stem)
            if c["trial"]:
                require(ids_hash(h.rx) == reference["records"][stem]["ids_sha256"], "direct IDs")
            frames[stem] = h
    require(len(sources) == 40 and len(frames) == len(links) == 400, "frame coverage")
    return sources, frames


def setup():
    plan, pin = job.read_plan()
    old, parent_lock, parent_plan, reference = public_inputs()
    files = model_files(old, plan)
    sources, frames = sources_and_frames(plan, old, parent_plan, reference)
    anchors = {s: reference["records"][s] for s in ANCHORS}
    lock = dict(stage=87, plan_sha256=pin, scorer_sha256=sha(Path(__file__)),
                stage84_score_lock_sha256=direct.PIN84, stage86_score_lock_sha256=LOCK86,
                stage85_scores_sha256=parent_lock["stage85_scores_sha256"],
                stage79_scorer_sha256=old["stage79_scorer_sha256"], convention=old["convention"],
                absolute_tolerances=metric.TOL, weight_sha256=old["weight_sha256"], packages=old["packages"],
                control_sha256={s: reference["case_sha256"][s] for s in ANCHORS},
                threads=metric.THREADS, trials=list(job.TRIALS), seeds=list(job.SEEDS), snr_db=list(job.SNRS),
                generated=1200, role="generated", expected_new_records=1200)
    return plan, lock, files, sources, frames, anchors


def valid_score(score):
    require(set(score) == set(direct.METRICS) and all(type(score[k]) is float for k in metric.TOL),
            "metric schema")
    metric.validate_score(score)


def control_report(scores, anchors, lock_pin):
    require(set(scores) == set(anchors) == set(ANCHORS), "two direct controls required")
    records = {}
    for stem in ANCHORS:
        score, expected = scores[stem], anchors[stem]["score"]
        valid_score(score)
        drift = {k: abs(score[k] - expected[k]) for k in metric.TOL}
        require(score["pixel_sha256"] == expected["pixel_sha256"] and
                all(drift[k] <= metric.TOL[k] for k in drift), f"direct control {stem} mismatch {drift}")
        records[stem] = dict(score=score, absolute_drift=drift, reference_sha256=digest(encode(anchors[stem])))
    return dict(stage=87, role="direct_control", lock_sha256=lock_pin, records=records)


def receipt(c, h, ids, source, score, lock_pin, parent_pin):
    valid_score(score)
    require(source["image_index"] == c["image_index"] and source["source_sha256"] == c["image_sha256"],
            "source mismatch")
    require(ids.dtype == np.dtype("<i4") and np.array_equal(ids[~h.mask], h.rx[~h.mask]), "unmasked edit")
    return dict(stage=87, lock_sha256=lock_pin, key=c["key"], image_index=c["image_index"],
                role="generated", parents=[parent_pin], ids_sha256=ids_hash(ids), errors=int((h.tx != ids).sum()),
                source_sha256=source["source_sha256"], score=score, score_sha256=digest(encode(score)))


class Scorer:
    def __init__(self, lock, files, sources, frames, anchors, readonly):
        self.lock, self.files, self.sources, self.frames = lock, files, sources, frames
        self.pin = digest(encode(lock))
        self.anchors, self.readonly = anchors, readonly
        self.model = None
        self.seen = {}

    def check_controls(self):
        scores = {k: v["score"] for k, v in load(CONTROLS)["records"].items()}
        ensure(CONTROLS, control_report(scores, self.anchors, self.pin), True)

    def initialize(self):
        require(not self.readonly, "no model in verification mode")
        model = metric.Models(self.files)
        scores = {s: model.score(self.sources[0], self.frames[s].rx) for s in ANCHORS}
        doc = control_report(scores, self.anchors, self.pin)
        if CONTROLS.exists():
            self.check_controls()
        else:
            ensure(CONTROLS, doc, False)
        self.model = model
        print("Matched 6/8 dB direct controls, including decoded pixel SHA-256",
              {s: r["absolute_drift"] for s, r in doc["records"].items()}, flush=True)

    def evaluate(self, c, missing=False):
        key, i = c["key"], c["image_index"]
        h = self.frames[c["stem"]]
        case = job.OUT / (key + ".json")
        row, parent_pin = job.verified_case(case, c, self.lock["plan_sha256"], h)
        if missing:
            return None
        ids = arrays(case.with_suffix(".npz"), row["array_sha256"])["ids"]
        path = SCORES / (key + ".json")
        q = (i, ids_hash(ids))
        if path.is_file():
            score = load(path)["score"]
        else:
            require(not self.readonly, "missing score " + key)
            if self.model is None:
                self.initialize()
            score = self.seen[q] if q in self.seen else self.model.score(self.sources[i], ids)
        result = receipt(c, h, ids, self.sources[i], score, self.pin, parent_pin)
        require(result["errors"] == row["after"] and result["ids_sha256"] == row["ids_sha256"]
                and self.seen.setdefault(q, score) == score, "score conflict " + key)
        return ensure(path, result, self.readonly)


def progress(cases, ready, done):
    """Only count an image in the prefix after both SNRs and all seeds are present."""
    rows = {}
    for t in job.TRIALS:
        group = [c for c in cases if c["trial"] == t]
        scored = [c for c in group if c["key"] in done]
        counts = Counter(c["image_index"] for c in scored)
        prefix = next((i for i in range(40) if counts[i] != 6), 40)
        rows[t] = dict(generated=sum(c["key"] in ready for c in group), scored=len(scored),
                       paired_image_prefix=prefix, balanced_prefix=prefix // 10 * 10,
                       by_snr={s: sum(c["snr_db"] == s for c in scored) for s in job.SNRS})
    return dict(generated=len(ready), scored=len(done), pending_ready=len(ready - set(done)), trials=rows)


def summary(t, keys, pins, lock_pin, readonly):
    path = RUN / f"stage87_t{t}_score_summary.json"
    require(len(keys) == 240, "trial size")
    if not keys <= pins.keys():
        require(not path.exists(), "incomplete archived scores")
        return
    data = dict(stage=87, trial=t, complete=True, lock_sha256=lock_pin, generated=240,
                case_sha256={k: pins[k] for k in sorted(keys)})
    if path.exists() or not readonly:
        ensure(path, data, readonly)


def run(readonly=False, seconds=None):
    deadline = None if seconds is None else time.monotonic() + seconds
    plan, lock, files, sources, frames, anchors = setup()
    cases = plan["cases"]
    keys = {c["key"] for c in cases}
    require(len(cases) == len(keys) == 1200, "generation plan")
    saved = {p.stem for p in SCORES.glob("*.json")}
    require(saved <= keys, "unknown score")
    if not readonly:
        SCORES.mkdir(exist_ok=True)
    if LOCK.exists() or saved or CONTROLS.exists() or not readonly:
        ensure(LOCK, lock, readonly)
    scorer = Scorer(lock, files, sources, frames, anchors, readonly)
    if saved or CONTROLS.exists():
        scorer.check_controls()
    pins = {}
    for c in cases:
        if c["key"] in saved:
            pins[c["key"]] = scorer.evaluate(c)
    groups = {t: {c["key"] for c in cases if c["trial"] == t} for t in job.TRIALS}
    for t, group in groups.items():
        summary(t, group, pins, scorer.pin, True)
    print("Verified 400 frames and", len(saved), "existing stage87 scores", flush=True)
    while True:
        ready = {p.stem for p in job.OUT.glob("*.json")}
        require(pins.keys() <= ready <= keys, "unknown or missing generation")
        for c in cases:
            key = c["key"]
            if key not in ready or key in pins:
                continue
            if deadline is not None and time.monotonic() >= deadline:
                break
            pin = scorer.evaluate(c, missing=readonly)
            if not readonly:
                pins[key] = pin
                if len(pins) % 12 == 0:
                    print("Scores", len(pins), "/ 1200", key, flush=True)
        for t, group in groups.items():
            summary(t, group, pins, scorer.pin, readonly)
        if deadline is None or time.monotonic() >= deadline or len(pins) == len(keys):
            break
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    require(sha(job.PLAN) == lock["plan_sha256"] and sha(Path(__file__)) == lock["scorer_sha256"],
            "changed plan or scorer")
    if pins:
        scorer.check_controls()
        ensure(LOCK, lock, True)
    require({p.stem for p in SCORES.glob("*.json")} == pins.keys()
            and all(sha(SCORES / (k + ".json")) == h for k, h in pins.items()), "concurrent score change")
    result = progress(cases, ready, pins)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--follow", action="store_true")
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.seconds is not None and (args.seconds <= 0 or not args.follow):
        parser.error("--seconds requires --follow and a positive value")
    run(args.verify_only or args.check_inputs, (args.seconds or 3300) if args.follow else None)


if __name__ == "__main__":
    main()
