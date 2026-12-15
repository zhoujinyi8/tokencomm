"""Rebuild the 40-image paired experiment from hashes, equality labels and scores.

At each token position the public code is the index of the first equal vector
among [sent, received, three no-class proposals, three with-class proposals,
no-class vote, with-class vote]. These labels are local to that position.
They permit testing changes and votes without releasing any original token IDs.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

import verify_stage84_controls as ctrl
import verify_stage84_generation as gen
import verify_stage84_phy as radio
from verify_stage84_controls import (NAMES, SEEDS, SNRS, DEFAULT, PINS, check, read, bits, sha,
                                     record_hash, paired, draws, labelled, write_once)

ARMS = ("vq_only","direct","no_class","supplied","vote_no_class","vote_supplied")
DIFFS = {
    "class_effect":("supplied","no_class"),
    "no_class_direct":("no_class","direct"),
    "supplied_direct":("supplied","direct"),
    "vote_no_class_direct":("vote_no_class","direct"),
    "vote_supplied_direct":("vote_supplied","direct"),
    "vote_no_class_full":("vote_no_class","no_class"),
    "vote_supplied_full":("vote_supplied","supplied"),
    "vote_class_effect":("vote_supplied","vote_no_class"),
}
OLD = "a89ea72cf8f746d4ad3a4804949793b2330649230ddbd49ece9f5db098d54eb4"
CONTROL = "45ee45430e3a5b7aba6d958a1c70b9c3a59cb4b84641aa6e80b513a326121279"


def encode_equal(columns):
    """Canonical source of each equivalence class, separately for each position."""
    x = np.asarray(columns)
    check(x.shape==(10,256) and x.dtype.kind in "iu" and 0<=x.min() and x.max()<1024,"vector grid")
    group = (x[:,None,:]==x[None,:,:]).argmax(axis=1)
    return (group.astype(np.uint8)+48).tobytes().decode("ascii")


def decode_equal(raw):
    check(isinstance(raw,str) and len(raw)==2560 and raw.isascii() and raw.isdigit(),"equality format")
    a = (np.frombuffer(raw.encode("ascii"),dtype=np.uint8)-48).reshape(10,256)
    check((a<=np.arange(10)[:,None]).all() and np.array_equal(a,a[a,np.arange(256)]),"invalid partition")
    return a


def keys(i,s):
    stem = f"im{i:02d}_db{s}"
    return [f"im{i:02d}_vq",stem+"_direct"] + [f"{stem}_seed{z}_c{m}" for m in (0,1) for z in SEEDS] + [
        stem+"_vote_c0",stem+"_vote_c1"]


def receiver_checks(a,mask,before):
    check(mask.shape==before.shape==(256,) and mask.dtype==before.dtype==np.bool_,"flags")
    check(np.array_equal(a[0]!=a[1],before),"input error map")
    check((a[2:,~mask]==a[1,~mask]).all(),"unmasked edit")
    votes = []
    for start,out in ((2,8),(5,9)):
        x,y,z = a[start:start+3]
        agreed = mask & (x==y) & (y==z)
        check(np.array_equal(a[out],np.where(agreed,x,a[1])),"non-unanimous replacement")
        votes.append(agreed)
    return votes


def counts(a,j,mask,agreed=None):
    before,after = a[1]!=a[0],a[j]!=a[0]
    def n(v):return int(v.sum())
    return dict(before=n(before),after=n(after),masked=n(mask),masked_correct=n(~after&mask),
                repaired=n(before&~after),spoiled=n(~before&after),unmasked_errors=n(after&~mask),
                changed=n(a[j]!=a[1]),selected=n(mask if agreed is None else agreed))


def frame(i,s,packet,document,hashes,score_pins):
    stem = f"im{i:02d}_db{s}"
    rows = document["frames"][stem]
    check(set(rows)=={"generated","equal"},"frame fields")
    frame_keys = keys(i,s)
    check(set(rows["generated"])==set(frame_keys[2:8]),"generator roles")
    link = packet["phy"][stem]
    a = decode_equal(rows["equal"])
    mask = bits(link["crc_bits"])
    selected = receiver_checks(a,mask,bits(link["before_bits"]))
    score_values = [packet["scores"][k] for k in frame_keys[:2]]
    id_hashes = [link["tx_sha256"],link["rx_sha256"]]
    recs = [packet["controls"]["records"][k]["score"] for k in frame_keys[:2]]
    changes = []
    for j,key in enumerate(frame_keys[2:],2):
        item = document["scores"][key]
        counter = counts(a,j,mask,None if j<8 else selected[j-8])
        check(counter["after"]==counter["before"]-counter["repaired"]+counter["spoiled"],"ID balance")
        if j<8:
            r = rows["generated"][key]
            check(all(counter[k]==r[k] for k in counter if k not in ("changed","selected")),"wrong counts "+key)
            digest = r["ids_sha256"]
            role,parents = "generated",[hashes[key]]
        else:
            start = 2+3*(j-8)
            parents = [link["phy_sha256"]]+[hashes[k] for k in frame_keys[start:start+3]]
            digest = item["score"]["ids_sha256"]
            role = "unanimous"
        values = ctrl.score(item,score_pins[key],key,role,parents,packet["images"][i],digest,counter["after"])
        id_hashes.append(digest)
        score_values.append(values)
        changes.append(counter)
        recs.append(item["score"])
    for j,k in combinations(range(10),2):
        equal = np.array_equal(a[j],a[k])
        check(equal==(id_hashes[j]==id_hashes[k]),"ID equivalence "+stem)
        if equal:
            check(recs[j]==recs[k],"repeated ID score changed")
    return np.array(score_values),changes


def aggregate(grid,changes,sample):
    check(grid.shape==(40,10,4) and np.isfinite(grid).all(),"incomplete 40-image panel")
    v = dict(zip(ARMS,[grid[:,0],grid[:,1],grid[:,2:5].mean(axis=1),
                       grid[:,5:8].mean(axis=1),grid[:,8],grid[:,9]]))
    deltas={name:v[b]-v[a] for name,(b,a) in DIFFS.items()}
    out = dict(means={k:labelled(x.mean(axis=0)) for k,x in v.items()},
               effects={k:paired(x,sample) for k,x in deltas.items()})
    out["by_seed"] = {}
    for j,z in enumerate(SEEDS):
        base = dict(v,no_class=grid[:,2+j],supplied=grid[:,5+j])
        out["by_seed"][str(z)] = {k:labelled((base[b]-base[a]).mean(axis=0)) for k,(b,a) in DIFFS.items()
                                  if k in ("class_effect","no_class_direct","supplied_direct")}
    totals = {}
    for name,idx in zip(ARMS[2:],((0,1,2),(3,4,5),(6,),(7,))):
        rows = [group[j] for group in changes for j in idx]
        result = {k:sum(q[k] for q in rows) for k in rows[0]}
        result.update(outputs=len(rows),positions=len(rows)*256)
        check(abs(result["after"]/result["positions"]-out["means"][name]["residual_ter"])<1e-12,"pooled TER")
        totals[name] = result
    out["token_counts"] = totals
    return out,deltas


def inputs(folder):
    packet = ctrl.verify(folder)
    check(packet["controls_sha256"]==CONTROL,"control source")
    channel = radio.verify(folder,require_sionna=True)
    check(channel["sionna_receipt_verified"],"radio comparisons")
    baseline,bpin=read(folder,"baseline")
    check(ctrl.analyze(packet)==baseline,"changed control summary")
    earlier = (Path(folder)/"stage83_paired_summary.json").read_bytes()
    check(sha(earlier)==OLD,"changed earlier comparison")
    audit,apin = read(folder,"token_audit")
    summary,spin = read(folder,"score_summary")
    expected = dict(stage=84,complete=True,plan_sha256=PINS["plan"],score_lock_sha256=PINS["score_lock"],
                    analysis_plan_sha256=PINS["analysis_plan"],records=760,direct=80,generated=480,votes=160,vq_only=40)
    check(all(summary[k]==v for k,v in expected.items()),"score coverage or lineage")
    check(len(summary["case_sha256"])==760 and all(summary["case_sha256"][k]==v
          for k,v in packet["controls"]["case_sha256"].items()),"control mismatch")
    pins = dict(PINS,controls=CONTROL,baseline=bpin,token_audit=apin,score_summary=spin,stage83_comparison=OLD)
    return packet,audit,summary,pins


def analyze(folder,document):
    packet,audit,summary,pins=inputs(folder)
    check(set(document)=={"stage","input_sha256","scores","frames","layout"} and
          document["stage"]==84 and document["input_sha256"]==pins and
          set(document["frames"])==set(packet["phy"]),"document grid")
    generation = gen.verify(folder,document,audit)
    check(generation["verified_generation_receipts"]==480,"generation receipt count")
    controls = packet["controls"]["records"]
    check(set(document["scores"])==set(summary["case_sha256"])-set(controls),"score grid")
    all_scores = dict(controls,**document["scores"])
    distinct = {}
    for item in all_scores.values():
        r = item["score"]
        ident = (r["source_sha256"],r["ids_sha256"])
        check(distinct.setdefault(ident,r)==r,"score cache consistency")
    check(summary["unique_scores"]==len(distinct),"score reuse count")
    sample = draws()
    groups,effects = {},{}
    for s in SNRS:
        results = [frame(i,s,packet,document,audit["case_sha256"],summary["case_sha256"]) for i in range(40)]
        group,effects[s] = aggregate(np.stack([a for a,_ in results]),[c for _,c in results],sample)
        groups[str(s)] = group
    return dict(stage=84,complete=True,images=40,physical_receptions=80,coordinates=240,new_generations=480,
                unanimous_outputs=160,verified_scores=760,unique_scores=len(distinct),seeds=list(SEEDS),
                repetitions_per_snr=1,by_snr=groups,
                eight_minus_six={k:paired(effects[8][k]-effects[6][k],sample) for k in DIFFS},
                generation_checks=generation,input_sha256=pins,
                estimator="Average seeds within images. Equally weight 40 images, four per fixed class. "
                          "20000 paired stratified bootstrap draws, seed 8406. Pointwise intervals.",
                limits="Same development partition and different images. One reception per SNR and image. "
                       "No charge for a supplied class and no new training. Vote outputs reuse proposals.")


def verify(folder=DEFAULT, write=False):
    folder=Path(folder)
    doc,digest=read(folder,"public_rows")
    scores,score_digest=read(folder,"score_rows",doc.pop("score_rows_sha256"))
    check(set(scores)=={"stage","scores"} and scores["stage"]==84 and "scores" not in doc,"score file layout")
    doc["scores"]=scores["scores"]
    result=analyze(folder,doc)
    result["public_rows_sha256"]=digest
    result["score_rows_sha256"]=score_digest
    if write:
        write_once(folder/"stage84_paired_summary.json", result)
    check(read(folder,"paired_summary")[0]==result,"summary changed")
    print("Verified stage84 complete panel with 480 generations, 160 unanimous outputs and 760 scores")
    return result,doc


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=DEFAULT)
    parser.add_argument("--write",action="store_true")
    opt=parser.parse_args()
    verify(opt.evidence,opt.write)
