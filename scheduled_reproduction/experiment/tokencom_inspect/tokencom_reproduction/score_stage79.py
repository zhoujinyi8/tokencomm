"""Offline Stage79 VQGAN, LPIPS and CLIP scoring with independent historical checks.

Use --follow to score new, finalized ID receipts until all planned cases finish.
Without flags, score all currently ready cases and exit. --verify-only validates a
complete run using saved score records, with no model imports. --check-inputs
only checks the files, plan and any ready ID records. No downloads are allowed.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
SRC = ROOT.parents[1] / "tokencom_official_reference"
PLAN = RUN / "stage79_plan.json"
PLAN79_SHA = "825216af80d8968e740435395cd9b31fa5e5567fe372cc778208e79e7056c47a"
CASES = RUN / "stage79_cases"
SCORES = RUN / "stage79_scores"
CACHE = RUN / "stage79_score_cache"
LOCK = RUN / "stage79_score_lock.json"
PROGRESS = RUN / "stage79_score_progress.json"
SUMMARY = RUN / "stage79_score_summary.json"
HISTORY = RUN / "stage62_matched_recovery"
BASE = "receiver_crc_with_cmi"
PIN62 = "c3d7907e2e48eb0fa77d838e246c5b8e1b6863e74e8caad4fd9054a722d63230"
LEDGER62 = "52a14f80a22f74b76a6fc8f6f618184177d2dc36b973d3f7f415687a4c9ce125"
TOL = {"psnr_raw": 1e-4, "lpips_normalized": 1e-5, "clip_clipped": 1e-5}
THREADS = 4


def check(ok, reason):
    if not ok:
        raise ValueError(f"Stage79: {reason}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, expected=None):
    data = path.read_bytes()
    check(expected is None or digest(data) == expected, path)
    return data


def load(path, expected=None):
    return json.loads(verified(path, expected))


def arrays(path, expected):
    with np.load(io.BytesIO(verified(path, expected)), allow_pickle=False) as values:
        return {k: values[k] for k in values.files}


def save(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False).encode()
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temp.write_bytes(data)
    os.replace(temp, path)


def ids_hash(ids):
    check(ids.shape == (256,) and ids.dtype.kind in "iu" and 0 <= ids.min() <= ids.max() < 1024, "invalid IDs")
    return digest(ids.astype("<i4", copy=False).tobytes())


def validate_cases(cases, old):
    expected = {(image, snr) for image in range(10) for snr in (6., 8.)}
    check(len(cases) == len({v["key"] for v in cases}) == 60, "missing or duplicate case keys")
    seeds = {c["seed"] for c in cases}
    check(len(seeds) == 3 and old["generation_seed"] in seeds, "seed coverage")
    coords = set()
    for c in cases:
        image, snr, trial = c["image_index"], c["snr_db"], c["trial"]
        stem = f"snr{old['snr_db'].index(snr)}_image{image:02d}_trial{trial}"
        check(c["stem"] == stem and trial == 1 and re.fullmatch(r"[A-Za-z0-9_-]+", c["key"]), c["key"])
        coords.add((image, snr, c["seed"]))
    check(coords == {(i, s, k) for i, s in expected for k in seeds}, "incomplete 10 x 2 x 3 design")


def check_history(c, ledger, audit61, selected, tokens, records):
    stem, idx = c["stem"], c["image_index"]
    path = HISTORY / (stem + ".json")
    receipt_hash = ledger["case_sha256"][path.name]
    receipt = load(path, receipt_hash)
    check(receipt["lock_sha256"] == PIN62 and all(receipt[k] == c[k] for k in
          ("image_index", "snr_db", "trial")), path)
    source = selected["rows"][idx]["image_sha256"]
    record = records[selected["selected_indices"][idx]]
    image = ROOT / "data/imagenette_stage5" / record["image"]
    check(receipt["source_sha256"] == record["sha256"] == source == sha(image), image)
    phy_name = stem + ".npz"
    check(receipt["source_phy_sha256"] == audit61["case_sha256"][phy_name], phy_name)
    phy = arrays(RUN / "stage61_matched_padded_inputs" / phy_name, receipt["source_phy_sha256"])
    check(phy["plan_sha256"].item() == ledger["plan_sha256"] and phy["lock_sha256"].item() == audit61["lock_sha256"]
          and phy["source_image_sha256"].item() == source and all(phy[k].item() == c[k] for k in
          ("image_index", "snr_db", "trial")), stem)
    ids = arrays(path.with_suffix(".npz"), receipt["latent_sha256"])
    tx, rx, mask = phy["transmitted"], phy["received"], phy["crc_token_mask"]
    check(mask.shape == (256,) and mask.dtype == np.bool_ and receipt["masked_tokens"]["receiver_crc"] == mask.sum(), stem)
    check(np.array_equal(tx, tokens[idx]) and np.array_equal(tx, ids["ideal_correct_tokens"])
          and np.array_equal(rx, ids["direct"]) and np.array_equal(ids[BASE][~mask], rx[~mask]), stem)
    rows = {}
    for name in ("direct", BASE):
        row, = (r for r in receipt["rows"] if r["path"] == name)
        ids_hash(ids[name])
        check(row["correct_tokens"] == int(np.sum(tx == ids[name])) and
              row["whole_image_ter"] == float(np.mean(ids[name] != tx)), path)
        rows[name] = row
    return dict(source_sha256=source, image=image, image_index=idx, receipt_sha256=receipt_hash,
                tx=tx, rx=rx, mask=mask, historical=ids[BASE], rows=rows)


def prepare():
    plan_data = verified(PLAN, PLAN79_SHA)
    plan = json.loads(plan_data)
    fixed = load(RUN / "stage62_matched_recovery_lock.json", PIN62)
    ledger = load(RUN / "stage62_matched_recovery_progress.json", LEDGER62)
    old = load(RUN / "stage61_matched_padded_recovery_plan.json", fixed["plan_sha256"])
    audit = load(RUN / "stage61_matched_padded_input_audit.json", fixed["input_audit_sha256"])
    check(ledger["complete"] and ledger["lock_sha256"] == PIN62 and
          ledger["plan_sha256"] == audit["plan_sha256"] == fixed["plan_sha256"], "historical inputs")
    check(sha(ROOT / "run_stage62_matched_recovery.py") == fixed["script_sha256"], "historical runner")
    cases = plan["cases"]
    validate_cases(cases, old)
    env = load(RUN / "stage46_environment.json", fixed["author_environment_sha256"])
    for name, expected in env["author_source_sha256"].items():
        check(sha(SRC / name) == expected, name)
    metric = load(RUN / "stage47_metrics_lock.json", fixed["metric_lock_sha256"])
    cache = Path.home() / ".cache"
    files = dict(clip=cache / "clip/ViT-B-32.pt", alex=cache / "torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
                 lpips=Path(importlib.util.find_spec("lpips").origin).parent / "weights/v0.1/alex.pth",
                 vq=ROOT / "pretrained/official_tokcom/last.ckpt")
    hashes = {k: sha(p) for k, p in files.items()}
    pins = old["input_sha256"]
    check(hashes == dict(clip=metric["clip_weight_sha256"], alex=metric["alexnet_sha256"],
                        lpips=metric["lpips_linear_sha256"], vq=pins["pretrained/official_tokcom/last.ckpt"]),
          "offline model identity mismatch")
    versions = {p: importlib.metadata.version(p) for p in env["packages"]}
    check(versions["lpips"] == "0.1.4", "LPIPS version")
    name = "runs/stage26_official_demo_tokens.npz"
    archive = arrays(ROOT / name, pins[name])
    selected = json.loads(archive["metadata"].item())
    check(selected["vqgan_sha256"] == hashes["vq"], "token source")
    check(sha(ROOT / "data/imagenette_stage5/token_cache/val.pt") ==
          pins["data/imagenette_stage5/token_cache/val.pt"], "original validation cache")
    manifest = ROOT / "data/imagenette_stage5/val.jsonl"
    records = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    histories = {}
    for c in cases:
        if c["stem"] not in histories:
            histories[c["stem"]] = check_history(c, ledger, audit, selected, archive["tokens"], records)
    identity = dict(stage=79, plan_sha256=digest(plan_data), scorer_sha256=sha(Path(__file__)),
                    stage62_lock_sha256=PIN62, stage62_ledger_sha256=LEDGER62, weight_sha256=hashes,
                    metric_lock_sha256=fixed["metric_lock_sha256"], stage62_seed=old["generation_seed"],
                    validation_manifest_sha256=sha(manifest), threads=THREADS, packages=versions,
                    same_versions_as_stage46=versions == env["packages"], absolute_tolerances=TOL,
                    convention="CPU raw VQGAN PSNR, [0,1] LPIPS Alex normalize=True and PIL CLIP ViT-B/32 cosine")
    return cases, histories, files, identity


def read_generated(c, plan_sha, history):
    path = CASES / (c["key"] + ".json")
    data = path.read_bytes()
    receipt = json.loads(data)
    check(receipt["plan_sha256"] == plan_sha and receipt["key"] == c["key"], path)
    for k in c:
        check(k not in receipt or receipt[k] == c[k], f"{path}: {k}")
    ids = arrays(path.with_suffix(".npz"), receipt["array_sha256"])["ids"]
    check(ids.dtype == np.dtype("<i4") and ids_hash(ids) == receipt["ids_sha256"], path)
    mask = history["mask"]
    check(np.array_equal(ids[~mask], history["rx"][~mask]), f"changed unmasked token in {path}")
    return ids, digest(data)


class Models:
    def __init__(self, files):
        import torch
        import clip
        import lpips
        from omegaconf import OmegaConf
        from torchvision import transforms
        sys.path.insert(0, str(SRC))
        from Network.Taming.models.vqgan import VQModel

        self.torch = torch
        torch.set_num_threads(THREADS)
        cfg = OmegaConf.load(SRC / "pretrained_maskgit/VQGAN/model.yaml")
        self.vq = VQModel(**cfg.model.params).eval()
        state = torch.load(files["vq"], map_location="cpu", weights_only=True)
        check(not self.vq.load_state_dict(state["state_dict"], strict=False).missing_keys, "incomplete VQGAN")
        del state
        torch.hub.set_dir(str(files["alex"].parent.parent))
        with patch.object(torch.hub, "download_url_to_file", side_effect=RuntimeError("Offline scoring only")):
            self.lpips = lpips.LPIPS(net="alex", model_path=str(files["lpips"]), verbose=False).eval()
        self.clip, self.process = clip.load(str(files["clip"]), device="cpu")
        self.clip.eval()
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
        self.to_pil = transforms.ToPILImage()
        self.references = {}

    def encode(self, x):
        return self.clip.encode_image(self.process(self.to_pil(x[0]))[None])

    def score(self, history, ids):
        from PIL import Image
        torch = self.torch
        key = history["source_sha256"]
        with torch.inference_mode():
            if key not in self.references:
                with Image.open(io.BytesIO(verified(history["image"], key))) as image:
                    original = self.transform(image.convert("RGB"))[None]
                self.references[key] = (original, self.encode(original))
            original, features = self.references[key]
            output = self.vq.decode_code(torch.from_numpy(ids.copy()).long().reshape(1, 16, 16))
            check(output.shape == (1, 3, 256, 256) and output.dtype == torch.float32 and
                  bool(torch.isfinite(output).all()), "invalid VQGAN decode")
            mse = float((output - original).square().mean())
            clipped = output.clamp(0, 1)
            distance = float(self.lpips(original, clipped, normalize=True).mean())
            cosine = float(torch.nn.functional.cosine_similarity(features, self.encode(clipped)).item())
            return dict(psnr_raw=-10 * math.log10(mse), lpips_normalized=distance, clip_clipped=cosine,
                        pixel_sha256=digest(output.numpy().astype("<f4", copy=False).tobytes()))


class Scorer:
    def __init__(self, files, lock_sha, verify_only):
        self.files, self.lock_sha, self.verify_only = files, lock_sha, verify_only
        self.model = None
        self.entries = {}

    def get(self, history, ids):
        key = ids_hash(ids)
        path = CACHE / f"image{history['image_index']:02d}_{key}.json"
        identity = dict(lock_sha256=self.lock_sha, image_index=history["image_index"],
                        source_sha256=history["source_sha256"], ids_sha256=key)
        if path in self.entries:
            return self.entries[path]
        if not path.exists():
            check(not self.verify_only, f"missing cache {path}")
            if self.model is None:
                self.model = Models(self.files)
            result = dict(**identity, **self.model.score(history, ids))
            validate_score(result)
            save(path, result)
        result = load(path)
        check(all(result[k] == v for k, v in identity.items()), path)
        validate_score(result)
        result.update(cache_sha256=sha(path))
        self.entries[path] = result
        return result


def validate_score(row):
    check(all(math.isfinite(row[k]) for k in TOL) and row["lpips_normalized"] >= 0 and
          -1.00001 <= row["clip_clipped"] <= 1.00001 and
          re.fullmatch(r"[0-9a-f]{64}", row["pixel_sha256"]), "invalid metric or raw pixel digest")


def historical_checks(scorer, history):
    controls = {}
    for name, array in (("direct", history["rx"]), (BASE, history["historical"])):
        current = scorer.get(history, array)
        drift = {k: abs(current[k] - history["rows"][name][k]) for k in TOL}
        check(all(drift[k] <= TOL[k] for k in TOL), f"stage62 {name} drift {drift}, {history['receipt_sha256']}")
        controls[name] = dict(**current, absolute_drift=drift)
    return controls


def make_row(c, identity, history, controls, ids, receipt_sha, scorer):
    result = scorer.get(history, ids)
    return dict(**{k: c[k] for k in ("key", "stem", "image_index", "trial", "snr_db", "seed")},
                plan_sha256=identity["plan_sha256"], ids_sha256=ids_hash(ids),
                source_sha256=history["source_sha256"], generation_receipt_sha256=receipt_sha,
                stage62_receipt_sha256=history["receipt_sha256"], score_lock_sha256=scorer.lock_sha,
                direct=controls["direct"], receiver_crc_with_cmi=controls[BASE], generated=result,
                changed_ids_vs_stage62=int(np.sum(ids != history["historical"])),
                direct_token_errors=int(np.sum(history["rx"] != history["tx"])),
                generated_token_errors=int(np.sum(ids != history["tx"])))


def average(rows):
    return {name: math.fsum(r[name] for r in rows) / len(rows) for name in TOL}


def paired_metrics(pairs):
    return dict(pairs=len(pairs),
                mean_delta=average([{k: b[k]-a[k] for k in TOL} for a, b in pairs]),
                mean_absolute_delta=average([{k: abs(b[k]-a[k]) for k in TOL} for a, b in pairs]))


def summarize(rows, old_seed, unique_count):
    groups = {}
    lookup = {(r["snr_db"], r["image_index"], r["seed"]): r for r in rows}
    for snr in (6., 8.):
        subset = [r for r in rows if r["snr_db"] == snr]
        seeds = sorted({r["seed"] for r in subset})
        image_rows = []
        for image in range(10):
            items = [r for r in subset if r["image_index"] == image]
            check(len(items) == len(seeds) == 3 and {r["seed"] for r in items} == set(seeds), "seed balance")
            check(all(r["direct"] == items[0]["direct"] and r[BASE] == items[0][BASE] for r in items),
                  "baseline differs within image")
            generated = average([r["generated"] for r in items])
            direct = {k: items[0]["direct"][k] for k in TOL}
            image_rows.append(dict(image_index=image, direct=direct, generated=generated,
                 seed_range={k: max(r["generated"][k] for r in items)-min(r["generated"][k] for r in items) for k in TOL},
                 paired_delta={k: generated[k] - direct[k] for k in TOL}))
        groups[str(snr)] = {name: average([r[name] for r in image_rows])
                            for name in ("direct", "generated", "paired_delta", "seed_range")}
        groups[str(snr)].update(images=10, trial=1, per_image=image_rows,
            by_seed={str(seed): average([r["generated"] for r in subset if r["seed"] == seed]) for seed in seeds},
            paired_seed_deltas={f"{b}_minus_{a}": paired_metrics([
                (lookup[snr, i, a]["generated"], lookup[snr, i, b]["generated"]) for i in range(10)])
                for a, b in combinations(seeds, 2)},
            stage62_seed_exact_ids=sum(r["changed_ids_vs_stage62"] == 0 for r in subset if r["seed"] == old_seed),
            improved_images={k: sum(r["paired_delta"][k] * (-1 if k == "lpips_normalized" else 1) > 0
                                     for r in image_rows) for k in TOL})
    baseline = [r for r in rows if r["seed"] == old_seed]
    check(len(baseline) == 20, "historical seed")
    snr_delta = {p: paired_metrics([(lookup[6., i, seed][p], lookup[8., i, seed][p]) for i in range(10)
                  for seed in ([old_seed] if p == "direct" else seeds)]) for p in ("direct", "generated")}
    return dict(stage=79, complete=True, cases=len(rows), source_receptions=20, unique_scores=unique_count,
                paired_snr_8_minus_6=snr_delta,
                plan_sha256=rows[0]["plan_sha256"], score_lock_sha256=rows[0]["score_lock_sha256"],
                max_absolute_drift={path: {k: max(r[path]["absolute_drift"][k] for r in baseline) for k in TOL}
                                    for path in ("direct", BASE)}, absolute_tolerances=TOL,
                stage62_seed_exact_ids=sum(r["changed_ids_vs_stage62"] == 0 for r in baseline),
                per_snr=groups, full_paper_reproduction_complete=False,
                interpretation="Trial 1 on 10 development images per SNR, with a supplied class label. "
                    "Means average three seeds within each image and then ten images. Paired deltas are generated "
                    "minus direct. Seed range is mean within-image maximum minus minimum. "
                    "Outputs with identical image and ID hashes share one independent VQGAN decode.")


def execute(*, follow=False, check_inputs=False, verify_only=False):
    cases, histories, files, identity = prepare()
    if check_inputs:
        ready = 0
        for c in cases:
            if (CASES / (c["key"] + ".json")).exists():
                read_generated(c, identity["plan_sha256"], histories[c["stem"]])
                ready += 1
        print(json.dumps(dict(**identity, ready=ready, historical_inputs=len(histories)), indent=2))
        return
    if not verify_only:
        SCORES.mkdir(exist_ok=True)
        CACHE.mkdir(exist_ok=True)
        if not LOCK.exists():
            save(LOCK, identity)
    check(load(LOCK) == identity, "score lock changed")
    scorer = Scorer(files, sha(LOCK), verify_only)
    controls, completed, hashes = {}, {}, {}
    print(f"Stage79 ready. {len(cases)} cases, {len(histories)} receptions.", flush=True)
    while True:
        check(sha(PLAN) == identity["plan_sha256"], "plan changed during scoring")
        for c in cases:
            key, stem = c["key"], c["stem"]
            if key in completed:
                continue
            receipt = CASES / (key + ".json")
            if not receipt.is_file():
                continue
            history = histories[stem]
            try:
                ids, input_sha = read_generated(c, identity["plan_sha256"], history)
            except json.JSONDecodeError:
                if follow and time.time() - receipt.stat().st_mtime < 10:
                    continue
                raise
            if stem not in controls:
                controls[stem] = historical_checks(scorer, history)
            row = make_row(c, identity, history, controls[stem], ids, input_sha, scorer)
            dest = SCORES / (key + ".json")
            if not dest.exists() and not verify_only:
                save(dest, row)
            check(load(dest) == row, f"saved score changed {key}")
            completed[key], hashes[dest.name] = row, sha(dest)
            if not verify_only:
                print(f"Scored {len(completed)}/{len(cases)} {key} unique={len(scorer.entries)}", flush=True)
                save(PROGRESS, dict(plan_sha256=identity["plan_sha256"], score_lock_sha256=scorer.lock_sha,
                     completed_cases=len(completed), expected_cases=len(cases), unique_scores=len(scorer.entries),
                     complete=len(completed) == len(cases), case_sha256=hashes))
        if len(completed) == len(cases) or not follow:
            break
        time.sleep(2)
    if len(completed) != len(cases):
        check(not verify_only, "missing generated receipt")
        print(f"{len(completed)} cases available. Run --follow to continue.", flush=True)
        return
    check(sha(PLAN) == identity["plan_sha256"] and sha(LOCK) == scorer.lock_sha, "experiment identity changed")
    rows = [completed[c["key"]] for c in cases]
    for row in rows:
        check(sha(CASES / (row["key"] + ".json")) == row["generation_receipt_sha256"], "input receipt changed")
    summary = summarize(rows, identity["stage62_seed"], len(scorer.entries))
    summary["case_sha256"] = hashes
    if verify_only:
        progress = load(PROGRESS)
        check(progress["complete"] and progress["case_sha256"] == hashes and
              progress["unique_scores"] == len(scorer.entries) and load(SUMMARY) == summary, "summary or progress")
    else:
        save(SUMMARY, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("case_sha256", "per_snr")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--follow", action="store_true")
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    execute(**vars(parser.parse_args()))
