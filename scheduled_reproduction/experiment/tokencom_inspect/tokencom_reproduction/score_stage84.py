"""Streaming CPU scoring for the 40-image TokCom development extension.

All comparisons use the frozen VQGAN + PSNR, LPIPS Alex, and CLIP implementation.
Unanimous replacement observes only the received IDs, CRC flags and three proposals.
The original image and transmitted IDs enter solely in metric and provenance checks.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

import score_stage79 as metrics
from score_stage79 import ROOT, RUN, SRC, arrays, ids_hash, load, sha, verified, save, validate_score

SPEC = "1d12edce3859753aca618a366c768d6248ad1e14b9b48e32c69300ca64f264d5"
OLD = "ea4609b27bbba3f856a75e5a71d1e53deb691aa6481a635eb11b03ae7aafc5b4"
PLAN = RUN/"stage84_plan.json"
LOCK = RUN/"stage84_score_lock.json"
SUMMARY = RUN/"stage84_score_summary.json"
SCORES = RUN/"stage84_scores"
CASES = RUN/"stage84_cases"
PREVIEW = RUN/"stage84_visual"
CACHE = RUN/"stage84_score_cache"
SEEDS = (20261124, 20261125, 20261126)


def check(ok, reason):
    if not ok:
        raise ValueError("Stage84: "+str(reason))


def bitmap(flags):
    check(flags.shape == (256,) and flags.dtype == np.bool_, "invalid flag array")
    return np.packbits(flags, bitorder="big").tobytes().hex()


def vote(received, mask, candidates):
    ids_hash(received)
    check(mask.dtype == np.bool_ and received.shape == mask.shape and len(candidates) == 3, "vote grid")
    for values in candidates:
        ids_hash(values)
        check(np.array_equal(values[~mask], received[~mask]), "proposal outside receiver mask")
    a, b, c = candidates
    selected = mask & (a == b) & (a == c)
    return np.where(selected, a, received).astype("<i4"), selected


def ensure(path, obj, readonly=False):
    if not path.exists():
        check(not readonly, "missing "+path.name)
        save(path, obj)
    check(load(path) == obj, "different "+path.name)
    return sha(path)


def setup():
    protocol = load(RUN/"stage84_analysis_plan.json", SPEC)
    check(protocol["seeds"] == list(SEEDS) and protocol["image_count"] == 40, "analysis grid")
    plan = load(PLAN)
    digest = sha(PLAN)
    check(plan["stage"] == 84 and plan["analysis_plan_sha256"] == SPEC and
          sha(ROOT/"run_stage84_multiseed.py") == plan["runner_sha256"], "generator or analysis changed")
    images = load(RUN/"stage84_images.json", plan["images_sha256"])
    channel = load(RUN/"stage84_phy.json", plan["phy_manifest_sha256"])
    check(channel["images_sha256"] == plan["images_sha256"] and channel["all_checks_passed"]
          and channel["tokens_sha256"] == images["tokens_sha256"], "PHY source")
    tx = arrays(RUN/"stage84_tokens.npz", images["tokens_sha256"])["tokens"]
    old = load(RUN/"stage81_score_lock.json", OLD)
    check(sha(Path(metrics.__file__)) == old["stage79_scorer_sha256"], "metric engine changed")
    check(metrics.THREADS == old["threads"] == 4, "CPU threads")
    pkg = {p: importlib.metadata.version(p) for p in old["packages"]}
    check(pkg == old["packages"], "package versions")
    cache = Path.home()/".cache"
    files = dict(vq=ROOT/"pretrained/official_tokcom/last.ckpt",
                 lpips=Path(importlib.util.find_spec("lpips").origin).parent/"weights/v0.1/alex.pth",
                 clip=cache/"clip/ViT-B-32.pt", alex=cache/"torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
    check({k:sha(v) for k,v in files.items()} == old["weight_sha256"], "weights changed")
    for name,pin in plan["author_source_sha256"].items():
        if name.startswith(("Network/Taming/", "pretrained_maskgit/VQGAN/")):
            check(sha(SRC/name) == pin, "VQGAN source")
    data = ROOT/"data/imagenette_stage5"
    listing = [json.loads(line) for line in verified(data/"val.jsonl",old["validation_manifest_sha256"]).splitlines()]
    sources, frames, coords = {}, {}, {}
    for row in images["rows"]:
        i = row["image_index"]
        rec = listing[row["source_index"]]
        path = data/rec["image"]
        check(sha(path)==row["image_sha256"]==rec["sha256"] and rec["label"]==row["label"]==i%10
              and ids_hash(tx[i])==row["ids_sha256"],"image/label/code mismatch")
        sources[i] = dict(image=path, image_index=i, source_sha256=rec["sha256"])
    for row in channel["rows"]:
        i,db,stem = row["image_index"],row["snr_db"],row["stem"]
        check(stem==f"im{i:02d}_db{db}" and row["image_sha256"]==sources[i]["source_sha256"], stem)
        frame = arrays(RUN/"stage84_phy"/(stem+".npz"),row["phy_sha256"])
        rx,mask = frame["received"],frame["crc_token_mask"]
        check(np.array_equal(frame["transmitted"],tx[i]) and ids_hash(rx)==row["rx_sha256"]
              and bitmap(rx!=tx[i])==row["before_bits"] and bitmap(mask)==row["crc_bits"], stem)
        frames[stem] = (i, rx, mask, row["phy_sha256"])
    check(len(sources)==40 and len(frames)==80,"image/PHY coverage")
    for c in plan["cases"]:
        stem,mode,z = c["stem"],c["class_mode"],c["seed"]
        i,_,_,pin = frames[stem]
        check(c["key"]==f"{stem}_seed{z}_c{mode}" and c["image_index"]==i and c["phy_sha256"]==pin
              and c["image_sha256"]==sources[i]["source_sha256"], "case identity")
        coords[stem,mode,z] = c
    check(len(plan["cases"]) == len(coords) == 480 and
          set(coords)=={(f"im{i:02d}_db{s}",m,z) for i in range(40) for s in (6,8) for m in (0,1) for z in SEEDS},
          "generation coverage")
    lock = {k:old[k] for k in ("weight_sha256","packages","threads","validation_manifest_sha256","convention",
                               "stage79_scorer_sha256")}
    lock.update(stage=84,stage81_score_lock_sha256=OLD,analysis_plan_sha256=SPEC,plan_sha256=digest,
                scorer_sha256=sha(Path(__file__)), expected_records=760, expected_generations=480,
                input_counts={"vq_only":40,"direct":80,"generated":480,"unanimous":160})
    return lock,files,tx,sources,frames,coords


class Cache:
    def __init__(self, files, lock_sha, readonly):
        self.files, self.lock_sha, self.readonly = files,lock_sha,readonly
        self.model = None
        self.seen = {}
        self.decoded = None

    def initialize(self):
        self.model = metrics.Models(self.files)
        decoder = self.model.vq.decode_code
        def remember(code):
            output = decoder(code)
            self.decoded = output.detach()
            return output
        self.model.vq.decode_code = remember

    def get(self, source, ids):
        i,h = source["image_index"],ids_hash(ids)
        key = f"im{i:02d}_{h}"
        path = CACHE/(key+".json")
        if key in self.seen:
            return self.seen[key]
        base = dict(lock_sha256=self.lock_sha,image_index=i,source_sha256=source["source_sha256"],ids_sha256=h)
        if not path.exists():
            check(not self.readonly, "absent "+key)
            if self.model is None:
                self.initialize()
            item = dict(base,**self.model.score(source,ids))
            validate_score(item)
            if i<10:
                import torchvision
                x = self.decoded
                check(metrics.digest(x.numpy().astype("<f4",copy=False).tobytes())==item["pixel_sha256"],key)
                raw = torchvision.io.encode_png((x[0].clamp(0,1)*255).to(self.model.torch.uint8).contiguous(),
                                              compression_level=3).numpy().tobytes()
                png = PREVIEW/(key+".png")
                if not png.exists():
                    tmp = png.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_bytes(raw)
                    tmp.rename(png)
                item["png_sha256"] = metrics.digest(raw)
                check(sha(png)==item["png_sha256"],"preview mismatch")
            self.decoded = None
            save(path,item)
        result = load(path)
        check(all(result[k]==v for k,v in base.items()),key)
        validate_score(result)
        if i<10:
            check(sha(PREVIEW/(key+".png"))==result["png_sha256"],"preview digest")
        self.seen[key] = dict(result,cache_sha256=sha(path))
        return self.seen[key]


def generated(c, plan_hash, frame, tx):
    key = c["key"]
    path = CASES/(key+".json")
    pin = sha(path)
    r = load(path,pin)
    check(r["plan_sha256"]==plan_hash and all(r[k]==v for k,v in c.items()),key)
    out = arrays(path.with_suffix(".npz"),r["array_sha256"])["ids"]
    _,rx,mask,_ = frame
    check(ids_hash(out)==r["ids_sha256"] and np.array_equal(out[~mask],rx[~mask]),key)
    before, after = rx!=tx, out!=tx
    for k,v in dict(before=before,after=after,repaired=before&~after,spoiled=~before&after,
                    masked=mask,masked_correct=mask&~after,unmasked_errors=after&~mask).items():
        check(r[k]==int(v.sum()),key+" "+k)
    return out,pin


def execute(*, follow=False, verify_only=False, check_inputs=False, seconds=3400):
    lock,files,tx,sources,frames,cases = setup()
    print("Inputs ready. 40 images, 80 CRC receptions, 480 generator cases.",flush=True)
    if check_inputs:
        return
    if not verify_only:
        for folder in (CACHE,SCORES,PREVIEW):
            folder.mkdir(exist_ok=True)
    pin = ensure(LOCK,lock,verify_only)
    cache = Cache(files,pin,verify_only)
    records,ready,emitted = {},{},set()
    goal = time.monotonic()+seconds

    def row(key,i,ids,role,parents):
        if key in records:
            return
        score = cache.get(sources[i],ids)
        item = dict(key=key,role=role,parents=parents,errors=int((tx[i]!=ids).sum()),score=score)
        records[key] = ensure(SCORES/(key+".json"),item,verify_only)
        if not verify_only and (len(records)%10==0 or len(records)==1):
            print(f"Scores {len(records)}/760 | distinct {len(cache.seen)} | {key}",flush=True)

    for i in range(40):
        row(f"im{i:02d}_vq",i,tx[i],"vq_only",[])
    for stem,(i,rx,_,phy) in frames.items():
        row(stem+"_direct",i,rx,"direct",[phy])
    while True:
        for coord,c in cases.items():
            if coord in ready or not (CASES/(c["key"]+".json")).is_file():
                continue
            stem,mode,z = coord
            i,rx,mask,phy = frames[stem]
            ids,parent = generated(c,lock["plan_sha256"],frames[stem],tx[i])
            row(c["key"],i,ids,"generated",[parent])
            ready[coord] = (ids,parent)
            keys = [(stem,mode,seed) for seed in SEEDS]
            if all(k in ready for k in keys):
                values = [ready[k] for k in keys]
                out,_ = vote(rx,mask,[v[0] for v in values])
                row(f"{stem}_vote_c{mode}",i,out,"unanimous",[phy]+[v[1] for v in values])
                emitted.add((stem,mode))
        if len(ready)==480:
            break
        check(not verify_only, "missing generator receipts")
        if not follow:
            print("Partial",len(ready),"generations and",len(emitted),"votes")
            return
        check(time.monotonic()<goal,"follow timeout")
        time.sleep(2)
    check(len(records)==760 and len(emitted)==160,"score coverage")
    summary = dict(stage=84,complete=True,plan_sha256=lock["plan_sha256"],score_lock_sha256=pin,
                   analysis_plan_sha256=SPEC,records=len(records),direct=80,generated=len(ready),votes=len(emitted),
                   vq_only=40,unique_scores=len(cache.seen),case_sha256=dict(sorted(records.items())))
    ensure(SUMMARY,summary,verify_only)
    print("Verified all 760 scores including 480 generated, 160 unanimous, 80 direct and 40 VQ controls.",
          len(cache.seen),"distinct image/ID pairs.",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--verify-only",action="store_true")
    mode.add_argument("--check-inputs",action="store_true")
    mode.add_argument("--follow",action="store_true")
    cli.add_argument("--seconds",type=int,default=3400)
    execute(**vars(cli.parse_args()))
