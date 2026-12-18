"""Replay both earlier trial-1 checkpoints from the largest available panel.

20 images were published first. The 30-image digest was also recorded before
the last 10 images ran. Both include worker metadata and the original receipt
ordering. No raw IDs, model or original inputs are needed for this check.
"""
import argparse
import json
from pathlib import Path

from verify_stage86_prefix import jobs, validate
import verify_stage86_receipts as audit

PINS = {
    20: "af7c8b62bd9bd458b45cfb00913524bd276f7a61141ff6c6d92ff7bc1a40ffab",
    30: "f899b228e7fdce88960edbf7a4dd3eac3ebebaa9eb562f1bc2c9d62ef5fda25e",
}


def checkpoint(frames, scores, hashes, count):
    coords = jobs(1, count)
    selected = [key for i, s, _ in coords for key in audit.keys(i, s, 1)[2:]]
    record = dict(stage=86, partial=True, trial=1, images=count,
                  plan_sha256=audit.PLAN, lock_sha256=audit.LOCK,
                  frames={stem: frames[stem] for _, _, stem in coords},
                  scores={key: scores[key] for key in selected},
                  case_sha256={key: hashes[key] for key in selected})
    return (json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def verify(folder, images):
    audit.check(type(images) is int and images in (30, 40), "trial 1 coverage")
    folder = Path(folder)
    if images == 30:
        doc, pin = audit.load_public(folder, "stage86_t1_i30_prefix")
        audit.check(pin == PINS[30], "incorrect 30-image file")
        validate(audit.inputs(folder, 1), doc, 1, images)
        frames, scores, hashes = doc["frames"], doc["scores"], doc["case_sha256"]
    else:
        result = audit.verify(folder, 1)
        def field(tag, key):
            source, pin = audit.load_public(folder, "stage86_t1_"+tag)
            audit.check(pin == result["digests"][tag], "changed trial 1 " + tag)
            return source[key]
        frames = field("public_rows", "frames")
        scores = field("score_rows", "scores")
        hashes = field("score_summary", "case_sha256")
    for count, expected in PINS.items():
        raw = checkpoint(frames, scores, hashes, count)
        audit.check(audit.sha(raw) == expected, f"{count}-image records changed")
        path = folder / f"stage86_t1_i{count}_prefix.json"
        if count == 20 or path.exists():
            audit.check(path.read_bytes() == raw, f"{count}-image file differs")
    print(f"Verified stage86 trial 1 continuity from 20 and 30 images through {images} images.")
    return dict(PINS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=audit.DEFAULT)
    cli.add_argument("--images", type=int, choices=(30, 40), required=True)
    opt = cli.parse_args()
    verify(opt.evidence, opt.images)
