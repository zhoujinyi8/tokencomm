"""Rebuild the matched 6/8 dB development panel for a complete trial prefix.

Use --through-trial N and --out rebuilt in the public snapshot. Only the local
export pipeline needs --write. Trial zero is a previously observed reference.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import analyze_stage86 as stats
import verify_stage84_public as initial
import verify_stage86_receipts as followup
from verify_stage84_controls import DEFAULT, SNRS, check, sha
from verify_stage84_public import ARMS


def baseline(folder):
    """Get unrounded original per-seed rows, after replaying their full audit."""
    previous, document = initial.verify(folder)
    packet, audit, records, _ = initial.inputs(folder)
    grids, changes = {}, {}
    for s in SNRS:
        results = [initial.frame(i,s,packet,document,audit["case_sha256"],records["case_sha256"])
                   for i in range(40)]
        grids[s] = np.stack([row for row, _ in results])
        changes[s] = [value for _, value in results]
    return grids, changes, previous


def tally(grid, changes):
    """Count actual ID edits. Repeated seed opportunities must stay explicit."""
    check(len(changes)==40 and all(len(row)==8 for row in changes),"per-image changes")
    result = {}
    for name, indices in zip(ARMS[2:],((0,1,2),(3,4,5),(6,),(7,))):
        counts = Counter()
        for i in range(40):
            for j in indices:
                x = changes[i][j]
                before, after = x["before"], x["after"]
                fixed, lost = x["repaired"], x["spoiled"]
                check(before==int(grid[i,1,0]*256) and after==int(grid[i,j+2,0]*256),
                      "ID counts disagree with frame score")
                check(after==before-fixed+lost and 0<=fixed<=before and 0<=lost<=256-before
                      and fixed+lost<=x["changed"]<=x["selected"]<=x["masked"]<=256,
                      "impossible transition")
                counts.update(x)
        counts["outputs"] = 40*len(indices)
        counts["positions"] = 256*counts["outputs"]
        counts["net_corrected"] = counts["repaired"]-counts["spoiled"]
        counts["wrong_to_different_wrong"] = counts["changed"]-counts["repaired"]-counts["spoiled"]
        result[name] = dict(counts)
    return result


def check_cache(cache, records):
    for row in records:
        key = (row["source_sha256"],row["ids_sha256"])
        values = tuple(row["score"][k] for k in (*stats.NAMES[1:],"pixel_sha256"))
        check(cache.setdefault(key,values)==values,"cross-trial score conflict")


def collect(folder, n):
    check(type(n) is int and 1<=n<=4,"follow-up trial count")
    folder = Path(folder)
    first, first_changes, previous = baseline(folder)
    grids = {0:first}
    execution, inputs = {}, {}
    changes = {"0":{str(s):tally(first[s],first_changes[s]) for s in SNRS}}
    cache = {}
    for t in range(1,n+1):
        verified = followup.verify(folder,t)
        check_cache(cache,verified["document"]["scores"].values())
        key = str(t)
        grids[t] = verified["grids"]
        execution[key] = verified["checks"]
        inputs[key] = verified["digests"]
        changes[key] = {}
        for s in SNRS:
            check(np.array_equal(first[s][:,0],grids[t][s][:,0]),"changed source controls")
            changes[key][str(s)] = tally(grids[t][s], verified["changes"][s])
    summary = stats.aggregate(grids)
    for s in ("6","8"):
        recomputed = summary["by_trial"]["0"]["by_snr"][s]
        for arm in ARMS:
            for metric in stats.NAMES:
                expected = previous["by_snr"][s]["means"][arm][metric]
                check(abs(recomputed["means"][arm][metric]-expected)<1e-10, "trial 0 control drift")
    counts = dict(additional_trials=n,additional_frames=80*n,paired_coordinates=240*n,
                  generated_outputs=480*n,derived_unanimous=160*n,verified_score_receipts=640*n,
                  unique_additional_image_and_id_scores=len(cache),additional_forward_symbols=80*n*1664,
                  combined_generations=480*(n+1),combined_frames=80*(n+1),images=40,
                  iterations_including_probes=sum(x["transformer_calls"] for x in execution.values()),
                  actual_calls_including_probes=sum(x["decoding_calls"] for x in execution.values()),
                  extra_probe_calls=sum(x["probe_999_exact"] for x in execution.values()))
    summary.update(execution=execution,per_trial_counts=changes,counts=counts,inputs=inputs,
                   first_summary_sha256=sha((folder/"stage84_paired_summary.json").read_bytes()),
                   limitations="Development images only. Category delivery, headers and feedback excluded. "
                   "All three seeds share each reception. Votes reuse the three proposals.")
    return summary, grids


def encoded(summary):
    return (json.dumps(summary,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()


def publish(targets, write):
    for path,raw in targets.items():
        if path.exists():
            check(path.is_file() and path.read_bytes()==raw, "existing file changed "+path.name)
        else:
            check(write, "missing "+path.name)
    if write:
        for path,raw in targets.items():
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(raw)
            check(path.read_bytes()==raw,"write failed "+path.name)


def verify(folder, n, write=False, out=None):
    from report_stage86 import artifacts
    folder = Path(folder)
    summary, grids = collect(folder,n)
    stem = f"TokCom_stage86_t{n}_"
    reports = artifacts(summary,grids)
    check(set(reports)=={stem+suffix for suffix in ("results.md","pairs.csv","results.svg")}
          and all(isinstance(v,bytes) and v for v in reports.values()), "reports")
    summary["artifacts_sha256"] = {k:sha(v) for k,v in reports.items()}
    path = folder/f"stage86_t{n}_paired_summary.json"
    publish({path:encoded(summary)},write)
    if out is not None:
        publish({Path(out)/k:v for k,v in reports.items()},True)
    print("Verified stage86 follow-up trials",n,"of 4,",480*n,"generations,",640*n,
          "score receipts, 40 paired images. SHA-256",sha(path.read_bytes()))
    return summary,grids


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=DEFAULT)
    cli.add_argument("--through-trial",type=int,choices=(1,2,3,4),required=True)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--out",type=Path)
    a = cli.parse_args()
    verify(a.evidence,a.through_trial,a.write,a.out)
