"""Generate the paired 6/8 dB class comparison on 40 Stage 84 images.

Run --prepare once after the image and PHY manifests pass verification. Launch
--shard 0, 1, 2 separately. Each process owns one seed and both class conditions.
--check-inputs and --verify-only never initialize the neural network.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

import run_stage81_multiseed as prior
from run_stage79_multiseed import RUN, check, save, sha


IMAGES = RUN / "stage84_images.json"
TOKENS = RUN / "stage84_tokens.npz"
PHY = RUN / "stage84_phy.json"
INPUTS = RUN / "stage84_phy"
PLAN = RUN / "stage84_plan.json"
OUT = RUN / "stage84_cases"
ANALYSIS = RUN / "stage84_analysis_plan.json"
ANALYSIS_PIN = "1d12edce3859753aca618a366c768d6248ad1e14b9b48e32c69300ca64f264d5"
SELECTION = "9b1aaad2cbca7bfcd7e82a7a5002fca610f055588ad07dc56300392f6410c141"
AUDIT = RUN / "stage84_token_audit.json"
SOURCE = RUN / "stage81_plan.json"
PLAN81 = "a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e"
GENERATOR81 = "bc5f91a6b2ad61a4d7784619c45b1ae2dbb04451c8a4db814010cfcfa521e57c"
SEEDS = (20261124, 20261125, 20261126)
SNRS = (6, 8)
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
ARMS = ("receiver_crc_without_cmi", "receiver_crc_with_cmi")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_archive(path, pin, names):
    raw = path.read_bytes()
    check(digest(raw) == pin, "input digest " + path.name)
    with np.load(BytesIO(raw), allow_pickle=False) as a:
        check(sorted(a.files) == sorted(names), "array fields " + path.name)
        return {k: a[k] for k in names}


def id_hash(ids):
    check(ids.shape == (256,) and ids.dtype == np.dtype("<i4") and
          0 <= ids.min() <= ids.max() < 1024, "invalid ID vector")
    return digest(ids.tobytes())


def validate_images(rows, tokens):
    check(tokens.shape == (40, 256) and len(rows) == 40, "image counts")
    for field in ("source_index", "image_sha256", "pixel_sha256"):
        check(len({row[field] for row in rows}) == 40, "duplicate " + field)
    for i, row in enumerate(rows):
        check(type(row["image_index"]) is int and row["image_index"] == i and
              type(row["label"]) is int and row["label"] == i % 10 and
              type(row["imagenet_id"]) is int and row["imagenet_id"] == LABELS[i % 10],
              "label or image order")
        check(row["ids_sha256"] == id_hash(tokens[i]), "image ID digest")


def frame(c):
    i, db = c["image_index"], c["snr_db"]
    stem = c["stem"]
    check(stem == f"im{i:02d}_db{db}" and 0 <= i < 40 and db in SNRS, "reception name")
    data = read_archive(INPUTS / (stem + ".npz"), c["phy_sha256"],
                        ("transmitted", "received", "crc_token_mask", "oracle_token_mask"))
    tx, rx = data["transmitted"], data["received"]
    for ids in (tx, rx):
        id_hash(ids)
    for mask in (data["crc_token_mask"], data["oracle_token_mask"]):
        check(mask.dtype == np.bool_ and mask.shape == (256,) and mask.sum() % 4 == 0, "packet mask")
    check(not ((rx != tx) & ~data["oracle_token_mask"]).any(), "reference packet coverage")
    if "before_bits" in c:
        check(c["tx_sha256"] == id_hash(tx) and c["rx_sha256"] == id_hash(rx), "PHY IDs")
        for field, values in (("before_bits", tx != rx), ("crc_bits", data["crc_token_mask"]),
                              ("oracle_bits", data["oracle_token_mask"])):
            check(c[field] == np.packbits(values).tobytes().hex(), "PHY bitmap " + field)
    # Reference masks are only checked for input integrity, never passed to inference.
    return SimpleNamespace(tx=tx, rx=rx, mask=data["crc_token_mask"])


def make_cases(images, tokens, links):
    validate_images(images, tokens)
    frames = {}
    for row in links:
        i, db = row["image_index"], row["snr_db"]
        check(type(i) is type(db) is int and 0 <= i < 40 and db in SNRS and
              (i, db) not in frames and row["image_sha256"] == images[i]["image_sha256"],
              "duplicate or unmatched reception")
        h = frame(row)
        check(np.array_equal(h.tx, tokens[i]) and row["before"] == np.count_nonzero(h.rx != h.tx),
              "transmitter or error count mismatch")
        frames[i, db] = row, bool(h.mask.any())
    check(len(frames) == 80, "missing receptions")
    probes, cases = set(), []
    for i, db, seed, mode in product(range(40), SNRS, SEEDS, (0, 1)):
        row, masked = frames[i, db]
        probe = masked and db not in probes and seed == SEEDS[0] and mode == 0
        if probe:
            probes.add(db)
        stem = row["stem"]
        cases.append(dict(key=f"{stem}_seed{seed}_c{mode}", stem=stem, image_index=i,
                          snr_db=db, image_sha256=row["image_sha256"], phy_sha256=row["phy_sha256"],
                          seed=seed, class_mode=mode, imagenet_id=images[i]["imagenet_id"], probe_999=probe))
    check(len(probes) == 2 and len(cases) == 480, "probe or case coverage")
    return cases


def expected_plan(created):
    check(sha(ANALYSIS) == ANALYSIS_PIN, "predeclared analysis changed")
    source = SOURCE.read_bytes()
    check(digest(source) == PLAN81 and sha(Path(prior.__file__)) == GENERATOR81, "generator version")
    base = json.loads(source)
    helper = sha(Path(prior.first.__file__))
    check(helper == base["stage79_runner_sha256"] and base["threads"] == 4 and
          base["seeds"] == list(SEEDS), "parent settings")
    config = {k: base[k] for k in ("weights", "author_source_sha256", "generation_parameters", "threads")}
    for name, pin in config["author_source_sha256"].items():
        check(sha(prior.OFFICIAL / name) == pin, "author source " + name)
    raw_images, raw_phy = IMAGES.read_bytes(), PHY.read_bytes()
    images, links = json.loads(raw_images), json.loads(raw_phy)
    check(links["stage"] == 84 and links["complete"] is True and links["all_checks_passed"] is True and
          links["images_sha256"] == digest(raw_images) and links["tokens_sha256"] == images["tokens_sha256"],
          "image and PHY lineage")
    selection = [{k: v for k, v in r.items() if k != "ids_sha256"} for r in images["rows"]]
    check(digest(json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()) == SELECTION,
          "image selection changed")
    tokens = read_archive(TOKENS, images["tokens_sha256"], ["tokens"])["tokens"]
    cases = make_cases(images["rows"], tokens, links["rows"])
    return dict(stage=84, created_utc=created, images=40, physical_receptions=80, expected_cases=480,
                paired_coordinates=240, class_modes=[0, 1], seeds=list(SEEDS), snr_db=list(SNRS),
                paths=list(ARMS), mask_field="crc_token_mask", shards=3, probe_count=2, dummy_label=0,
                analysis_plan_sha256=ANALYSIS_PIN, selection_sha256=SELECTION,
                images_sha256=digest(raw_images), phy_manifest_sha256=digest(raw_phy),
                tokens_sha256=images["tokens_sha256"], runner_sha256=sha(Path(__file__)),
                stage81_generator_sha256=GENERATOR81, stage81_plan_sha256=PLAN81,
                stage79_runner_sha256=helper, cases=cases, **config,
                protocol="One stored reception per image and SNR. Fixed receiver CRC mask, three paired seeds. "
                         "Supply the mapped ImageNet class or drop the label. Pass received IDs as the "
                         "reference argument. Check dummy 999 against dummy 0 at the first nonempty mask per SNR "
                         "with seed 20261124. Retain empty masks as unchanged controls with zero model calls.",
                limits="Class transmission cost is excluded. Repeated seeds share the same reception.")


def prepare():
    check(not PLAN.exists() and not OUT.exists() and not AUDIT.exists(), "existing plan or outputs")
    plan = expected_plan(datetime.now(timezone.utc).isoformat())
    check(sha(prior.MODEL) == plan["weights"]["pretrained/official_tokcom/MaskGIT_ImageNet_256.pth"],
          "MaskGIT checkpoint")
    OUT.mkdir()
    save(PLAN, plan)
    print("Prepared", len(plan["cases"]), "cases", sha(PLAN), flush=True)


def read_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    expected = expected_plan(plan["created_utc"])
    check(json.dumps(plan, sort_keys=True) == json.dumps(expected, sort_keys=True) and OUT.is_dir(),
          "plan or inputs changed")
    return plan, digest(raw)


def generate(gen, c, rx, mask):
    """The generation boundary excludes original IDs, true packet errors, and all other metadata."""
    if not mask.any():
        check(not c["probe_999"], "probe requires a masked input")
        return rx.copy(), 0, None
    torch = gen.torch
    x = torch.from_numpy(rx.copy()).long().reshape(1, 16, 16)
    m = torch.from_numpy(mask.copy()).bool().reshape_as(x)
    mode = c["class_mode"]
    label = c["imagenet_id"] if mode else 0

    def sample(value):
        # The callback's reference is a second copy of the received IDs. The real masked
        # hit fraction is computed outside MaskGIT, using the final generated vector.
        y, n = gen.generate(x, x.clone(), m, c["seed"], value, mode)
        check(gen.calls == n and gen.label == value and gen.mode == mode, "conditioning")
        return y.numpy().reshape(-1).astype("<i4"), n

    ids, steps = sample(label)
    probe = None
    if c["probe_999"]:
        check(mode == 0 and c["seed"] == SEEDS[0], "probe condition")
        other, n = sample(999)
        probe = bool(np.array_equal(other, ids) and n == steps)
        check(probe, "dummy label changed output")
    return ids, steps, probe


def receipt(c, pin, shard, h, ids, steps, probe):
    token_hash = id_hash(ids)
    mode = c["class_mode"]
    check(type(shard) is int and shard in range(3) and SEEDS[shard] == c["seed"], "seed shard")
    check(mode in (0, 1) and c["imagenet_id"] == LABELS[c["image_index"] % 10], "class condition")
    masked = int(h.mask.sum())
    check(type(steps) is int and (0 < steps <= 32 if masked else steps == 0), "step count")
    check(probe is (True if c["probe_999"] else None) and
          (not c["probe_999"] or (masked and mode == 0 and shard == 0)), "probe record")
    check(np.array_equal(ids[~h.mask], h.rx[~h.mask]), "unmasked edit")
    before, after = h.rx != h.tx, ids != h.tx
    hits = int((~after & h.mask).sum())
    return dict(c, plan_sha256=pin, ids_sha256=token_hash, shard=shard, path=ARMS[mode],
                origin="fresh" if masked else "empty_crc_passthrough", masked=masked,
                before=int(before.sum()), after=int(after.sum()), repaired=int((before & ~after).sum()),
                spoiled=int((~before & after).sum()), masked_correct=hits, ter_af=hits/256,
                unmasked_errors=int((after & ~h.mask).sum()), steps=steps, dropped_steps=steps*(1-mode),
                conditioned_steps=steps*mode, dummy_label=None if mode else 0,
                provided_label=c["imagenet_id"] if mode else None, probe_999_exact=probe)


def verified_case(path, c, pin, shard, h):
    raw = path.read_bytes()
    row = json.loads(raw)
    arrays = read_archive(path.with_suffix(".npz"), row["array_sha256"], ["ids"])
    expected = receipt(c, pin, shard, h, arrays["ids"], row["steps"], row["probe_999_exact"])
    check(all(row[k] == v and type(row[k]) is type(v) for k, v in expected.items()),
          "invalid receipt " + c["key"])
    return row, digest(raw)


def completed(path, c, pin, shard, h):
    if not path.exists():
        return False
    verified_case(path, c, pin, shard, h)
    return True


def store_ids(archive, ids):
    # An interrupted run may leave a finished archive without its JSON receipt.
    if not archive.exists():
        tmp = archive.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, ids=ids)
        tmp.rename(archive)
    pin = sha(archive)
    old = read_archive(archive, pin, ["ids"])["ids"]
    check(id_hash(old) == id_hash(ids), "orphan IDs differ")
    return pin


def shard_cases(plan, shard, limit=40):
    check(type(shard) is int and shard in range(3) and limit in (10, 20, 30, 40), "shard or limit")
    selected = [c for c in plan["cases"] if c["seed"] == SEEDS[shard] and c["image_index"] < limit]
    check(len(selected) == 4*limit, "shard coverage")
    return selected


def run(shard, limit):
    plan, pin = read_plan()
    cases = shard_cases(plan, shard, limit)
    gen = None
    for c in cases:
        path = OUT / (c["key"] + ".json")
        h = frame(c)
        if completed(path, c, pin, shard, h):
            continue
        if gen is None and h.mask.any():
            gen = prior.Generator(plan)
            print("Ready", shard, gen.torch.__version__, os.getpid(), flush=True)
        start = time.monotonic()
        ids, n, probe = generate(gen, c, h.rx, h.mask)
        row = receipt(c, pin, shard, h, ids, n, probe)
        row.update(array_sha256=store_ids(path.with_suffix(".npz"), ids),
                   torch_version=str(gen.torch.__version__) if n else None,
                   worker_pid=os.getpid(), elapsed_seconds=time.monotonic()-start)
        check(sha(PLAN) == pin, "plan changed during generation")
        save(path, row)
        print(c["key"], "steps", n, "probe", probe, flush=True)
    print("Verified shard", shard, "cases", len(cases), flush=True)


def verify():
    plan, pin = read_plan()
    cases = plan["cases"]
    keys = {c["key"] for c in cases}
    check(len(keys) == len(cases) == 480, "case count")
    for suffix in ("json", "npz"):
        check({p.stem for p in OUT.glob("*." + suffix)} == keys, "incomplete " + suffix + " coverage")
    hashes, probes = {}, []
    passthrough = conditioned = dropped = 0
    for c in cases:
        key = c["key"]
        row, hashes[key] = verified_case(OUT / (key + ".json"), c, pin, SEEDS.index(c["seed"]), frame(c))
        if row["probe_999_exact"] is True:
            probes.append(key)
        passthrough += int(row["steps"] == 0)
        conditioned += row["conditioned_steps"]
        dropped += row["dropped_steps"]
    check(len(probes) == 2 and sha(PLAN) == pin, "probe count or plan identity")
    result = dict(stage=84, complete=True, all_checks_passed=True, plan_sha256=pin,
                  analysis_plan_sha256=ANALYSIS_PIN, completed_cases=len(hashes), case_sha256=hashes,
                  physical_receptions=80, paired_coordinates=240, probe_999_exact=len(probes), probe_keys=probes,
                  unmasked_edits=0, empty_crc_passthrough=passthrough, fresh_cases=len(cases)-passthrough,
                  reported_conditioned_steps=conditioned, reported_dropped_steps=dropped,
                  runner_sha256=plan["runner_sha256"], images_sha256=plan["images_sha256"],
                  phy_manifest_sha256=plan["phy_manifest_sha256"])
    if not AUDIT.exists():
        save(AUDIT, result)
    check(json.dumps(json.loads(AUDIT.read_bytes()), sort_keys=True) == json.dumps(result, sort_keys=True),
          "audit changed")
    print("Verified 480 outputs and 2 placeholder probes. Empty-mask passthroughs:", passthrough,
          "Audit SHA-256", sha(AUDIT), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--shard", type=int, choices=range(3))
    cli.add_argument("--limit-images", type=int, choices=(10, 20, 30, 40), default=40)
    args = cli.parse_args()
    if args.check_inputs:
        expected_plan("read-only")
        print("Verified the 40 image inputs, 80 receptions and 480 coordinates.", flush=True)
    elif args.prepare:
        prepare()
    elif args.verify_only:
        verify()
    else:
        run(args.shard, args.limit_images)
