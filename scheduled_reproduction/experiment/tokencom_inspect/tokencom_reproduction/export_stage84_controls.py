"""Collect the stage84 VQ and direct score receipts from the local run."""
import argparse
import json
from pathlib import Path
from verify_stage84_controls import PINS, read, check, record_hash, sha, write_once, verify, SNRS

RUN = Path(__file__).resolve().parent/"runs"


def receipt(folder,key,pin=None):
    raw = (folder/"stage84_scores"/(key+".json")).read_bytes()
    record = json.loads(raw)
    check(record_hash(record)==sha(raw) and (pin is None or sha(raw)==pin),key)
    r = record["score"]
    cache = f"im{r['image_index']:02d}_{r['ids_sha256']}"
    path = folder/"stage84_score_cache"/(cache+".json")
    check(sha(path.read_bytes())==r["cache_sha256"] and
          json.loads(path.read_bytes())=={k:v for k,v in r.items() if k!="cache_sha256"},"cache "+key)
    if r["image_index"]<10:
        check(sha((folder/"stage84_visual"/(cache+".png")).read_bytes())==r["png_sha256"],"preview "+key)
    return record,sha(raw)


def export(folder):
    images = read(folder,"images",PINS["images"])[0]
    for name,pin in PINS.items():
        read(folder,name,pin)
    rows,pins = {},{}
    for r in images["rows"]:
        prefix = f"im{r['image_index']:02d}_"
        for suffix in ("vq",*(f"db{s}_direct" for s in SNRS)):
            key = prefix+suffix
            rows[key],pins[key] = receipt(folder,key)
    check(len(rows)==120,"missing direct or VQ receipts")
    result = dict(stage=84,inputs=PINS,records=rows,case_sha256=pins)
    write_once(folder/"stage84_controls.json",result)
    packet = verify(folder)
    print("Collected and validated",len(rows),"controls",packet["controls_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=RUN)
    export(p.parse_args().runs)
