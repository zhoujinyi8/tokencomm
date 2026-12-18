"""Reconstruct byte-identical stage 84/85 inputs without changing the public record.

Run from the experiment directory with python -B runs/rebuild_stage87_inputs.py.
--check-inputs validates development JPEGs, code and 400 saved channel receipts
without a checkpoint or inference. --verify-only replays all 400 channels
using a previously restored token archive and never writes.

The ten historical control images are encoded only to check their combined
token digest. The original stage26 and stage61 binary archives are not needed.
Only original public SHA-256 matches can be installed. No files are replaced.
"""
import argparse
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
sys.path.insert(0, str(ROOT))
import prepare_stage84_images as im
import cache_stage84_phy as first
import cache_stage85_phy as extra
from prepare_stage84_images import check, checked, digest

PLAN84 = "b655e548d87c2d9c41dee7a1b0db29a8dde784c83b574ad88ca7b0f20f47b65a"
PHY85 = "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28"
SIONNA85 = "550bff547f48e1cdd117e25c02b83e79124d0d61e662e697a1ebe9e4e557fd9a"
TRIALS = (1, 2, 3, 4, 0)


def install(path, raw, pin):
    """Publish fully validated bytes atomically without clobbering an existing file."""
    check(digest(raw) == pin, f"unexpected output digest {path.name}")
    if path.exists():
        check(checked(path, pin) == raw, "existing file differs " + path.name)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".rebuilding-") as work:
        tmp = Path(work) / path.name
        tmp.write_bytes(raw)
        checked(tmp, pin)
        try:
            os.link(tmp, path)
        except FileExistsError:
            check(checked(path, pin) == raw, "concurrent output differs")
            return False
    check(checked(path, pin) == raw, "disk verification " + path.name)
    return True


def development():
    plan = json.loads(checked(RUN / "stage84_plan.json", PLAN84))
    doc = json.loads(checked(first.IMAGES, plan["images_sha256"]))
    im.verify_public(doc)
    check(plan["tokens_sha256"] == doc["tokens_sha256"] and
          plan["weights"]["pretrained/official_tokcom/last.ckpt"] == im.VQ_SHA == doc["vqgan_sha256"],
          "stage84 token or weight pin")
    for name, pin in plan["author_source_sha256"].items():
        im.pin(im.OFFICIAL / name, pin)
    versions = {k: importlib.metadata.version(k) for k in doc["versions"]}
    check(versions == doc["versions"], "encoder package versions: " + repr(versions))
    manifest = json.loads(checked(im.DATA / "manifest.json", im.METADATA))
    check(tuple(manifest["class_names"]) == im.NAMES, "label mapping")
    records = [json.loads(s) for s in checked(im.DATA / "val.jsonl", im.VAL).splitlines()]
    check(len(records) == doc["source_rows"] == 100, "validation set")
    for key in ("sha256", "pixel_sha256"):
        check(len({r[key] for r in records}) == 100, "duplicate validation data")
    blobs, resized = [], set()
    for j, rec in enumerate(records):
        check(rec["label"] == j // 10, "label order")
        raw = checked(im.DATA / rec["image"], rec["sha256"])
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            check(digest(rgb.tobytes() + str(rgb.size).encode()) == rec["pixel_sha256"], "pixel pin")
            resized.add(digest(rgb.resize((256, 256), Image.Resampling.BILINEAR).tobytes()))
        blobs.append(raw)
    check(len(resized) == 100, "duplicate resize")
    for k, row in enumerate(doc["rows"]):
        i = row["source_index"]
        check(row["image_index"] == k and i == im.INDICES[k] and
              (row["label"], row["image_sha256"], row["pixel_sha256"]) ==
              (records[i]["label"], records[i]["sha256"], records[i]["pixel_sha256"]), "image mapping")
    return plan, doc, blobs


def encode(doc, blobs):
    """Use the pinned CPU VQGAN and original per-image (batch 1) preprocessing."""
    im.pin(im.VQ, im.VQ_SHA)
    import torch
    from omegaconf import OmegaConf
    from torchvision import transforms
    sys.path.insert(0, str(im.OFFICIAL))
    from Network.Taming.models.vqgan import VQModel

    torch.set_num_threads(doc["threads"])
    cfg = OmegaConf.load(im.OFFICIAL / "pretrained_maskgit/VQGAN/model.yaml")
    model = VQModel(**cfg.model.params).eval()
    state = torch.load(im.VQ, map_location="cpu", weights_only=True)["state_dict"]
    check(not model.load_state_dict(state, strict=False).missing_keys, "missing VQGAN parameters")
    del state
    preprocess = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def one(i):
        with Image.open(io.BytesIO(blobs[i])) as image:
            x = preprocess(image.convert("RGB"))[None]
        _, _, (_, _, code) = model.encode(x)
        return code.reshape(256).cpu().numpy().astype(im.DTYPE)

    results = []
    with torch.inference_mode():
        historical = np.stack([one(i) for i in im.CONTROL])
        im.verify_tokens(historical, 10)
        check(digest(historical.tobytes()) == doc["historical_ids_sha256"] == im.BASELINE, "historical IDs")
        print("Historical VQGAN digest matched all 2,560 IDs", flush=True)
        for row in doc["rows"]:
            token = one(row["source_index"])
            check(digest(token.tobytes()) == row["ids_sha256"], f"token hash, image {row['image_index']}")
            results.append(token)
            if len(results) % 5 == 0:
                print("Exact VQGAN vectors", len(results), "/ 40", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, tokens=np.stack(results))
    raw = buf.getvalue()
    im.verify_archive(raw, doc)
    return raw


def input_records(plan, doc):
    records = {}
    for stage, module, pin, check_pin in ((84, first, extra.OLD, extra.CHECK84), (85, extra, PHY85, SIONNA85)):
        phy = json.loads(checked(module.SUMMARY, pin))
        lock = json.loads(checked(module.LOCK, phy["phy_lock_sha256"]))
        cross = json.loads(checked(RUN / f"stage{stage}_sionna_check.json", check_pin))
        check(phy["stage"] == stage and phy["complete"] and phy["all_checks_passed"]
              and all(phy[k] == v for k, v in lock.items()) and phy["backend"] == "numpy_reference"
              and phy["versions"]["numpy"] == np.__version__
              and phy["images_sha256"] == plan["images_sha256"] and phy["tokens_sha256"] == doc["tokens_sha256"],
              f"stage {stage} provenance")
        checked(Path(module.__file__), phy["runner_sha256"])
        for name, h in phy["source_sha256"].items():
            checked(ROOT / name, h)
        protocol = first.protocol()
        if stage == 85:
            check(phy["stage84_phy_sha256"] == plan["phy_manifest_sha256"] == extra.OLD and
                  phy["stage84_sionna_sha256"] == extra.CHECK84, "anchor trial")
            protocol.update(trials=extra.TRIALS, noise_trial_stride=extra.STRIDE,
                            packet_seed="noise_base + 100001000*trial + 10**6*image + 10**4*snr_index + 100*packet + 1")
        check(protocol == phy["protocol"], f"stage {stage} channel protocol")
        count = 80 * len(protocol["trials"])
        check(cross["source_phy_sha256"] == pin and cross["all_checks_passed"] and cross["complete"]
              and cross["frames"] == len(cross["rows"]) == len(phy["rows"]) == count
              and not any(cross["mismatches"].values()) and phy["controls"] == cross["controls"],
              f"stage {stage} archived Sionna verification")
        byname = {r["stem"]: r for r in cross["rows"]}
        for row in phy["rows"]:
            t, i, db = row["trial"], row["image_index"], row["snr_db"]
            stem = extra.name(i, db, t) if t else f"im{i:02d}_db{db}"
            check(stem == row["stem"] and t in protocol["trials"] and 0 <= i < 40 and db in first.SNR_INDEX
                  and (t, i, db) not in records and row["tx_sha256"] == doc["rows"][i]["ids_sha256"]
                  and row["image_sha256"] == doc["rows"][i]["image_sha256"], "receipt identity " + stem)
            check(not any(byname[stem]["mismatches"].values()) and
                  all(row[k] == v for k, v in byname[stem].items() if k != "mismatches"), "archived check " + stem)
            records[t, i, db] = row
    check(len(records) == 400, "channel coverage")
    return records


def pack_verified(values, image, expected):
    """Reproduce cache_stage84_phy.pack in memory and check all fields before writing."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **values)
    raw = buf.getvalue()
    trial, db = expected["trial"], expected["snr_db"]
    row = first.summarize(image, db, values, digest(raw))
    if trial:
        row.update(stem=extra.name(image["image_index"], db, trial), trial=trial)
    mismatch = sorted(k for k in set(row) | set(expected) if row.get(k) != expected.get(k))
    check(row == expected, f"{expected['stem']} replay differed: {mismatch}")
    return raw


def rebuild(records, readonly):
    _, _, images, tokens = first.inputs()
    link = extra.Reference()
    restored = 0
    for t in TRIALS:
        directory = extra.DEST if t else first.DEST
        noise = extra.noise_base(t) if t else first.NOISE_BASE
        count = 0
        for i, image in enumerate(images):
            for db in first.SNR_INDEX:
                row = records[t, i, db]
                path = directory / (row["stem"] + ".npz")
                values = link.receive(tokens[i], i, db, noise_base=noise)
                raw = pack_verified(values, image, row)
                if readonly:
                    check(checked(path, row["phy_sha256"]) == raw, "archive " + path.name)
                else:
                    restored += int(install(path, raw, row["phy_sha256"]))
                count += 1
        print("Trial", t, "verified", count, "exact channel archives", flush=True)
    for directory, trial0 in ((first.DEST, True), (extra.DEST, False)):
        targets = {v["stem"] for (t, _, _), v in records.items() if (t == 0) == trial0}
        check({p.stem for p in directory.glob("*.npz")} == targets, "unexpected channel files")
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--check-inputs", action="store_true", help="No weights, writes or inference")
    choice.add_argument("--verify-only", action="store_true", help="Check existing NPZs only")
    args = parser.parse_args()
    plan, doc, blobs = development()
    records = input_records(plan, doc)
    print("Validated 100 development images, the 40-image selection, code pins and 400 public records", flush=True)
    if args.check_inputs:
        return
    if first.TOKENS.exists() or args.verify_only:
        raw = checked(first.TOKENS, doc["tokens_sha256"])
    else:
        raw = encode(doc, blobs)
        install(first.TOKENS, raw, doc["tokens_sha256"])
    im.verify_archive(raw, doc)
    print("Verified 40 vectors / 10240 IDs and token archive", digest(raw), flush=True)
    count = rebuild(records, args.verify_only)
    print(f"400 channel archives verified, {count} newly restored, {400-count} already present. "
          "5 receptions per image and SNR. No new MaskGIT predictions.")


if __name__ == "__main__":
    main()
