"""Local checked export. No raw image, transmitted code or reconstructed IDs leave the machine."""
import argparse
from pathlib import Path
import json

import numpy as np

from export_stage84_controls import receipt, RUN
from score_stage79 import ids_hash, arrays
import verify_stage84_controls as ctrl
import verify_stage84_public as public
from verify_stage84_controls import PINS, read, sha, check, SNRS


def fetch_frame(folder,packet,i,s,hashes,score_pins,document,partial):
    stem = f"im{i:02d}_db{s}"
    keys = public.keys(i,s)
    phy = packet["phy"][stem]
    source = arrays(folder/"stage84_phy"/(stem+".npz"),phy["phy_sha256"])
    tx,rx,mask = (source[k] for k in ("transmitted","received","crc_token_mask"))
    check(ids_hash(tx)==phy["tx_sha256"] and ids_hash(rx)==phy["rx_sha256"] and
          np.array_equal(mask,ctrl.bits(phy["crc_bits"])),stem)
    generator = {}
    columns = [tx,rx]
    for key in keys[2:8]:
        path = folder/"stage84_cases"/(key+".json")
        raw = path.read_bytes()
        r = json.loads(raw)
        check(r["key"]==key and r["plan_sha256"]==PINS["plan"] and r["phy_sha256"]==phy["phy_sha256"]
              and r["image_sha256"]==phy["image_sha256"],key)
        if partial:
            hashes[key] = sha(raw)
        check(sha(raw)==hashes[key],"changed generation "+key)
        check(public.gen.receipt_hash(packet["cases"][key],phy,r)==hashes[key],"control "+key)
        ids = arrays(path.with_suffix(".npz"),r["array_sha256"])["ids"]
        check(ids_hash(ids)==r["ids_sha256"] and np.array_equal(ids[~mask],rx[~mask]),"IDs "+key)
        columns.append(ids)
        generator[key]=r
    for j in (2,5):
        a,b,c=columns[j:j+3]
        result=rx.copy()
        take=mask & (a==b) & (a==c)
        result[take]=a[take]
        columns.append(result)
    for j,key in enumerate(keys[2:],2):
        row,pin=receipt(folder,key,None if partial else score_pins[key])
        check(row["score"]["ids_sha256"]==ids_hash(columns[j]) and
              row["errors"]==int((tx!=columns[j]).sum()),"score mismatch "+key)
        if partial:
            score_pins[key]=pin
        document["scores"][key]=row
    document["frames"][stem]=dict(generated=generator,equal=public.encode_equal(columns))
    public.frame(i,s,packet,document,hashes,score_pins)


def extract(folder, check_images=None):
    partial=check_images is not None
    if partial:
        packet=ctrl.verify(folder)
        hashes,score_pins,pins={},{},dict(PINS)
    else:
        packet,audit,summary,pins=public.inputs(folder)
        hashes,score_pins=audit["case_sha256"],summary["case_sha256"]
    packet["cases"]={c["key"]:c for c in packet["docs"]["plan"]["cases"]}
    result=dict(stage=84,input_sha256=pins,scores={},frames={},
                layout="256 labels per vector, vector-major. Each decimal digit refers to the first equal vector "
                       "at that position. Order: sent, received, no class x3, supplied x3, no-class vote, supplied vote.")
    for i in range(check_images or 40):
        for s in SNRS:
            fetch_frame(folder,packet,i,s,hashes,score_pins,result,partial)
    if partial:
        print("Read-only coordinate checks",len(result["frames"]),"receptions",len(hashes),"generations",
              len(result["scores"]),"non-control scores. No evidence written.")
        return
    public.analyze(folder,result)
    def publish(tag,doc):
        path=folder/("stage84_"+tag+".json")
        data=(json.dumps(doc,indent=1,separators=(",",":"),allow_nan=False)+"\n").encode()
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        check(path.read_bytes()==data,"existing public data differs")
        print("Verified public export",tag,len(data),"bytes",sha(data))
        return sha(data)
    result["score_rows_sha256"]=publish("score_rows",dict(stage=84,scores=result.pop("scores")))
    publish("public_rows",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=RUN)
    parser.add_argument("--check-images",type=int,choices=(10,20,30,40))
    args=parser.parse_args()
    extract(args.runs,args.check_images)
