"""Encode a rank-balanced expansion of the stage5 development set.

Default requires original images and author weights. --verify-public FILE
verifies the public image identities and receipt structure without either.
--verify-only checks local tokens and input hashes without neural inference.
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
DATA = ROOT / "data/imagenette_stage5"
OFFICIAL = ROOT.parents[1] / "tokencom_official_reference"
VQ = ROOT / "pretrained/official_tokcom/last.ckpt"
OUTPUT = RUN / "stage84_images.json"
ARCHIVE = RUN / "stage84_tokens.npz"
LOCK = RUN / "stage84_images.lock"
NAMES = ("tench", "English springer", "cassette player", "chain saw", "church",
         "French horn", "garbage truck", "gas pump", "golf ball", "parachute")
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
SELECTION = "9b1aaad2cbca7bfcd7e82a7a5002fca610f055588ad07dc56300392f6410c141"
BASELINE = "aecb0738cdb7f2d232575aee14bb0d8d6d48267a3e3bf6cf3c7b76234c6f1637"
PLAN83 = "3f381722b784d94a42d8fb569878ecc933e55b1598e19c217bae314fb5df1dde"
VAL = "0c2b11e0fdb7fd8925f75f9686632aa578982f835a81081295e0137d1c41dfdb"
METADATA = "70c11d546b052d95d56d63aeadeef262780d59ade4451a7ee498d0bf42342660"
VQ_SHA = "e38a3aed8c86e8d47436f611325b3a23888cab70a0cc56c13cd84e8d4aab6e71"
DEMO = "cf1e038f146e2778afa4c66f75cc35e2369bab134ada6034e8462464c0ef64ca"
CONTROL = tuple(range(0, 100, 10))
INDICES = tuple(i+rank for rank in range(1, 5) for i in CONTROL)
DTYPE = np.dtype("<i4")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    b = path.read_bytes()
    check(digest(b) == expected, "changed " + path.name)
    return b


def pin(path, expected):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    check(h.hexdigest() == expected, "changed " + path.name)


def canonical(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def select(records, controls):
    check(len(records) == 100 and len(controls) == 10, "development grid")
    check(all(type(r["label"]) is int and r["label"] == i//10 for i, r in enumerate(records)),
          "label order")
    for key in ("sha256", "pixel_sha256"):
        check(len({r[key] for r in records}) == 100, "duplicate " + key)
    check(all((r["source_index"], r["label"], r["class_name"], r["image_sha256"]) ==
              (j, i, NAMES[i], records[j]["sha256"])
              for i, (j, r) in enumerate(zip(CONTROL, controls))), "stage26 exclusion")
    rows = [dict(image_index=i, source_index=j, label=j//10, imagenet_id=LABELS[j//10],
                 image_sha256=records[j]["sha256"], pixel_sha256=records[j]["pixel_sha256"])
            for i, j in enumerate(INDICES)]
    check(canonical(rows) == SELECTION, "pinned selection")
    return rows


def verify_tokens(tokens, count=40):
    check(tokens.dtype.str == "<i4" and tokens.shape == (count, 256), "token layout")
    check(np.all((tokens >= 0) & (tokens < 1024)), "VQGAN codebook range")


def control_ids(tokens, prior):
    verify_tokens(tokens, 10)
    verify_tokens(prior, 10)
    check(digest(prior.tobytes()) == BASELINE and np.array_equal(prior, tokens),
          "historical token mismatch")
    return digest(tokens.tobytes())


def protocol():
    return dict(stage=84, images=40, classes=10, images_per_class=4, source_rows=100, threads=4,
                dataset="Imagenette stage5 validation", val_sha256=VAL, manifest_sha256=METADATA,
                selection_sha256=SELECTION, stage83_plan_sha256=PLAN83, vqgan_sha256=VQ_SHA,
                stage26_tokens_sha256=DEMO, historical_ids_sha256=BASELINE,
                excluded_source_indices=list(CONTROL), matched_historical_ids=2560,
                selection="Exclude the first image of each class. Take ranks 2 to 5 in rank-major order.",
                preprocessing="RGB, Resize((256,256)), ToTensor, author VQGAN encoder, CPU",
                limits="Disjoint from the ten stage26 and stage83 images. Same development split. "
                       "No independent test set or guarantee of pretraining disjointness.",
                script_sha256=digest(Path(__file__).read_bytes()))


def verify_public(doc):
    expected = protocol()
    check(set(doc) == set(expected) | {"tokens_sha256", "rows", "versions"}, "document fields")
    check(all(type(doc[k]) is type(v) and v == doc[k] for k, v in expected.items()), "protocol drift")
    check(set(doc["versions"]) == {"torch", "torchvision", "Pillow", "numpy", "omegaconf"}
          and all(re.fullmatch(r"[a-zA-Z0-9.+_-]+", v) for v in doc["versions"].values()), "versions")
    rows = doc["rows"]
    check(len(rows) == 40 and canonical([{k: v for k, v in r.items() if k != "ids_sha256"}
                                         for r in rows]) == SELECTION, "public image selection")
    check(all(re.fullmatch("[0-9a-f]{64}", p) for p in
              [doc["tokens_sha256"], *[r["ids_sha256"] for r in rows]]), "token digests")
    check(len({r["ids_sha256"] for r in rows}) == 40, "duplicate token vectors")


def verify_archive(data, doc):
    verify_public(doc)
    check(digest(data) == doc["tokens_sha256"], "archive hash")
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        check(a.files == ["tokens"], "unexpected arrays")
        values = a["tokens"]
    verify_tokens(values)
    check(all(digest(v.tobytes()) == r["ids_sha256"] for r, v in zip(doc["rows"], values)),
          "individual IDs")


def inputs():
    from PIL import Image
    metadata = json.loads(checked(DATA/"manifest.json", METADATA))
    check(tuple(metadata["class_names"]) == NAMES, "class mapping")
    records = [json.loads(line) for line in checked(DATA/"val.jsonl", VAL).splitlines()]
    prior = checked(RUN/"stage26_official_demo_tokens.npz", DEMO)
    with np.load(io.BytesIO(prior), allow_pickle=False) as a:
        history = json.loads(a["metadata"].item())
        old = a["tokens"]
    check(history["vqgan_sha256"] == VQ_SHA and history["selected_indices"] == list(CONTROL),
          "historical inputs")
    rows = select(records, history["rows"])
    plan = json.loads(checked(RUN/"stage83_plan.json", PLAN83))
    check(tuple(plan["class_labels"]) == LABELS and {c["image_sha256"] for c in plan["cases"]}
          == {r["image_sha256"] for r in history["rows"]}, "stage83 controls")
    for source, expected in plan["author_source_sha256"].items():
        pin(OFFICIAL/source, expected)
    pin(VQ, VQ_SHA)
    sources = []
    resized = set()
    for r in records:
        data = checked(DATA/r["image"], r["sha256"])
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
            check(digest(rgb.tobytes()+str(rgb.size).encode()) == r["pixel_sha256"], "image pixels")
            resized.add(digest(rgb.resize((256, 256), Image.Resampling.BILINEAR).tobytes()))
        sources.append(data)
    check(len(resized) == 100, "identical preprocessed images")
    return rows, old, sources


def encode(rows, old, sources):
    import importlib.metadata
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from torchvision import transforms
    sys.path.insert(0, str(OFFICIAL))
    from Network.Taming.models.vqgan import VQModel

    torch.set_num_threads(4)
    cfg = OmegaConf.load(OFFICIAL/"pretrained_maskgit/VQGAN/model.yaml")
    model = VQModel(**cfg.model.params).eval()
    state = torch.load(VQ, map_location="cpu", weights_only=True)["state_dict"]
    check(not model.load_state_dict(state, strict=False).missing_keys, "missing VQGAN weights")
    del state
    preprocess = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def one(index):
        with Image.open(io.BytesIO(sources[index])) as image:
            x = preprocess(image.convert("RGB"))[None]
        _, _, (_, _, code) = model.encode(x)
        return code.reshape(256).cpu().numpy().astype(DTYPE)

    results = []
    with torch.inference_mode():
        regenerated = np.stack([one(j) for j in CONTROL])
        control_ids(regenerated, old)
        print("Matched all 2560 historical VQGAN IDs", flush=True)
        for r in rows:
            code = one(r["source_index"])
            results.append(code)
            if len(results) % 5 == 0:
                print("Encoded", len(results), "/ 40", flush=True)
    tokens = np.stack(results)
    verify_tokens(tokens)
    f = io.BytesIO()
    np.savez_compressed(f, tokens=tokens)
    data = f.getvalue()
    rows = [dict(r, ids_sha256=digest(v.tobytes())) for r, v in zip(rows, tokens)]
    versions = {k: importlib.metadata.version(k) for k in ("torch", "torchvision", "Pillow", "numpy", "omegaconf")}
    doc = dict(**protocol(), rows=rows, versions=versions, tokens_sha256=digest(data))
    verify_archive(data, doc)
    return data, doc


def publish(data, doc, dest=OUTPUT, archive=ARCHIVE):
    verify_archive(data, doc)
    check(not dest.exists(), "existing manifest")
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        for path, content in ((archive, data), (dest, (json.dumps(doc, indent=2)+"\n").encode())):
            tmp = Path(work)/path.name
            tmp.write_bytes(content)
            if path == archive and archive.exists():
                check(archive.read_bytes() == data, "inconsistent orphan token archive")
            else:
                os.link(tmp, path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--verify-public", type=Path)
    group.add_argument("--verify-only", action="store_true")
    group.add_argument("--check-inputs", action="store_true")
    args = cli.parse_args()
    if args.verify_public:
        verify_public(json.loads(args.verify_public.read_bytes()))
        print("Verified stage84 public selection, 40 images across 10 classes")
        return
    if args.verify_only or args.check_inputs:
        inputs()
        if args.verify_only:
            verify_archive(ARCHIVE.read_bytes(), json.loads(OUTPUT.read_bytes()))
            print("Verified 40 token vectors, the archive and public manifest")
        print("Verified 100 development inputs, old image identities and model pins")
        return
    with LOCK.open("x") as owner:
        try:
            owner.write(str(os.getpid()))
            owner.flush()
            check(not OUTPUT.exists(), "existing manifest, use --verify-only")
            rows, old, sources = inputs()
            print("Starting author encoding with four CPU threads", flush=True)
            data, doc = encode(rows, old, sources)
            publish(data, doc)
            print("Complete stage84 images", digest(OUTPUT.read_bytes()), flush=True)
        finally:
            owner.close()
            LOCK.unlink()


if __name__ == "__main__":
    main()
