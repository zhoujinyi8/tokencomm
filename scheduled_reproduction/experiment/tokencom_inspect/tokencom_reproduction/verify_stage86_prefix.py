"""Checkpoint a balanced image prefix and verify existing receipts without claiming a complete draw."""
import argparse
from pathlib import Path

from verify_stage84_controls import DEFAULT, SNRS, SEEDS, check, sha
import verify_stage86_receipts as audit


def jobs(trial, count):
    audit.trial_id(trial)
    check(type(count) is int and count in (10,20,30), "balanced checkpoint count")
    return [(i,s,f"im{i:02d}_db{s}_t{trial}") for i in range(count) for s in SNRS]


def extract(folder, trial, count):
    import export_stage86 as local
    folder=Path(folder)
    packet=audit.inputs(folder,trial)
    doc=dict(stage=86,partial=True,trial=trial,images=count,plan_sha256=audit.PLAN,lock_sha256=audit.LOCK,
             frames={},scores={},case_sha256={})
    for i,s,_ in jobs(trial,count):
        local.frame(folder,packet,doc,i,s,trial,doc["case_sha256"],True)
    validate(packet,doc,trial,count)
    raw=local.encode(doc)
    path=folder/f"stage86_t{trial}_i{count}_prefix.json"
    local.save(path,raw)
    print("Checked",path.name,len(raw),"bytes",sha(raw))


def validate(packet, doc, trial, count):
    coords=jobs(trial,count)
    check(set(doc)=={"stage","trial","images","plan_sha256","lock_sha256","partial","frames","scores","case_sha256"}
          and doc["stage"]==86 and doc["partial"] is True and type(doc["trial"]) is int
          and doc["trial"]==trial==packet["trial"] and doc["images"]==count
          and doc["plan_sha256"]==audit.PLAN and doc["lock_sha256"]==audit.LOCK, "prefix protocol")
    expected={k for i,s,_ in coords for k in audit.keys(i,s,trial)[2:]}
    check(set(doc["frames"])=={stem for _,_,stem in coords} and
          set(doc["scores"])==set(doc["case_sha256"])==expected and len(expected)==16*count,"coverage")
    cache={}
    for r in list(packet["controls"].values())+list(doc["scores"].values()):
        key=(r["image_index"],r["ids_sha256"])
        audit.same(cache.setdefault(key,r["score"]),r["score"],"inconsistent metrics")
    for i,s,_ in coords:
        audit.frame(i,s,packet,doc,doc["case_sha256"])
    return dict(images=count,paired=6*count,generated=12*count,votes=4*count,scores=16*count,
                receptions=2*count,per_seed={z:4*count for z in SEEDS})


def verify(folder, trial, count):
    prefix=f"stage86_t{trial}_i{count}_prefix"
    doc,pin=audit.load_public(folder,prefix)
    result=validate(audit.inputs(folder,trial),doc,trial,count)
    print("Verified partial stage86 draw",trial,"images",count,"generations",result["generated"],
          "votes",result["votes"],"scores",result["scores"],pin)
    return result,pin


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=DEFAULT)
    cli.add_argument("--trial",type=int,choices=(1,2,3,4),required=True)
    cli.add_argument("--images",type=int,choices=(10,20,30),required=True)
    cli.add_argument("--export",action="store_true",help="Read the private run directory to export receipts.")
    args=cli.parse_args()
    if args.export:
        extract(args.evidence,args.trial,args.images)
    verify(args.evidence,args.trial,args.images)
