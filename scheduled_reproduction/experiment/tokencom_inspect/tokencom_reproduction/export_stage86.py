"""Validate one completed follow-up draw and export de-identified receipts.

The package contains within-position equivalence labels and hashes. It never
contains token IDs, reconstructed pixel data or individual image file paths.
Run --check-images 10 for a read-only check during a trial.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from score_stage79 import arrays, ids_hash, RUN
from verify_stage84_controls import SNRS, bits, check, sha
from verify_stage84_public import encode_equal


def encode(item):
    return (json.dumps(item, separators=(",", ":"), ensure_ascii=True, allow_nan=False)+"\n").encode()


def save(path, raw):
    # Prevent any observer from seeing a partially written JSON.
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp)/path.name
            temp.write_bytes(raw)
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
    check(path.read_bytes()==raw, "different export "+path.name)


def generation(folder, c, plan_sha, rx, mask):
    path = folder/"stage86_cases"/(c["key"]+".json")
    raw = path.read_bytes()
    receipt = json.loads(raw)
    check(all(receipt[k]==v and type(receipt[k]) is type(v) for k,v in c.items())
          and receipt["plan_sha256"]==plan_sha, "wrong generation "+c["key"])
    values = arrays(path.with_suffix(".npz"),receipt["array_sha256"])
    check(set(values)=={"ids"} and values["ids"].dtype==np.dtype("<i4"), "invalid generated array")
    ids = values["ids"]
    check(ids_hash(ids)==receipt["ids_sha256"] and np.array_equal(ids[~mask],rx[~mask]),
          "inconsistent output "+c["key"])
    return ids, receipt, sha(raw)


def votes(rx, mask, proposals):
    check(len(proposals)==6 and mask.shape==rx.shape and mask.dtype==np.bool_, "proposal grid")
    out = []
    for offset in (0,3):
        trio = np.stack(proposals[offset:offset+3])
        accepted = mask & (trio.min(axis=0)==trio.max(axis=0))
        agreed = rx.copy()
        agreed[accepted] = trio[0,accepted]
        out.append(agreed)
    return out


def frame(folder, packet, doc, i, s, t, pins, partial):
    import verify_stage86_receipts as public
    stem = f"im{i:02d}_db{s}_t{t}"
    keys = public.keys(i,s,t)
    link = packet["phy"][stem]
    source = arrays(folder/"stage85_phy"/(stem+".npz"),link["phy_sha256"])
    tx, rx, mask = [source[k] for k in ("transmitted","received","crc_token_mask")]
    check(ids_hash(tx)==link["tx_sha256"] and ids_hash(rx)==link["rx_sha256"] and
          np.array_equal(tx!=rx,bits(link["before_bits"])) and np.array_equal(mask,bits(link["crc_bits"])),stem)
    generated,columns,parents = {}, [tx,rx], []
    for key in keys[2:8]:
        ids, receipt, digest = generation(folder,packet["cases"][key],public.PLAN,rx,mask)
        generated[key] = receipt
        columns.append(ids)
        parents.append(digest)
    columns.extend(votes(rx,mask,columns[2:]))
    for j,key in enumerate(keys[2:]):
        raw = (folder/"stage86_scores"/(key+".json")).read_bytes()
        if partial:
            pins[key] = sha(raw)
        check(sha(raw)==pins[key], "score checksum "+key)
        r = json.loads(raw)
        p = [parents[j]] if j<6 else [link["phy_sha256"],*parents[(j-6)*3:(j-5)*3]]
        check(r["ids_sha256"]==ids_hash(columns[j+2]) and r["parents"]==p
              and r["errors"]==int((tx!=columns[j+2]).sum()), "score identity "+key)
        doc["scores"][key] = r
    doc["frames"][stem] = dict(generated=generated,equal=encode_equal(columns))
    public.frame(i,s,packet,doc,pins)


def extract(folder, trial, check_images=None):
    import verify_stage86_receipts as public
    check(type(trial) is int and trial in (1,2,3,4),"trial")
    check(check_images is None or check_images in (10,20,30,40), "balanced prefix")
    folder = Path(folder)
    packet = public.inputs(folder,trial)
    prefix = f"stage86_t{trial}_"
    partial = check_images is not None
    if partial:
        pins = {}
    else:
        summary = (folder/(prefix+"score_summary.json")).read_bytes()
        receipt = json.loads(summary)
        check(receipt["trial"]==trial and receipt["complete"] is True and receipt["stage"]==86,
              "missing complete score grid")
        pins = receipt["case_sha256"]
    doc = dict(stage=86,trial=trial,plan_sha256=public.PLAN,frames={},scores={})
    for i in range(check_images or 40):
        for s in SNRS:
            frame(folder,packet,doc,i,s,trial,pins,partial)
    count = len(doc["frames"])
    check(set(doc["scores"])==set(pins) and len(pins)==count*8,"extra scores")
    if partial:
        print("Checked",count,"receptions",count*6,"generations",count*2,"votes. No evidence written.")
        return
    check(count==80 and len(pins)==640, "incomplete export")
    scores = encode(dict(stage=86,trial=trial,scores=doc.pop("scores")))
    doc["score_rows_sha256"] = sha(scores)
    doc["score_summary_sha256"] = sha(summary)
    for tag, raw in (("score_rows",scores),("public_rows",encode(doc))):
        path = folder/(prefix+tag+".json")
        save(path,raw)
        print("Checked",path.name,len(raw),sha(raw))
    public.verify(folder,trial)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,default=RUN)
    cli.add_argument("--trial",type=int,choices=(1,2,3,4),required=True)
    cli.add_argument("--check-images",type=int,choices=(10,20,30,40))
    args=cli.parse_args()
    extract(args.runs,args.trial,args.check_images)
