"""Check the third reception (trial 2) against its balanced checkpoints.

The complete public replay also traces the only two CRC misses through all
six generation outputs and both unanimous votes at their original positions.
"""
import argparse
import json
from pathlib import Path

import verify_stage86_receipts as audit
from verify_stage86_prefix import jobs, validate

PINS = {
    10: "1a520504cbf78e20b645d4ce5948d3bed470e4731f5ac6b3f5e6d3c8ec49d7f7",
    20: "a734274bd97730a37decca9bb29b27d7c50fbd77981b1081eb017c85de79a745",
}
MISSED_FRAME = "im32_db6_t2"


def checkpoint(doc, count):
    """Restore original frame, class, seed and vote order, including score hashes."""
    coords = jobs(2, count)
    selected = [k for i, s, _ in coords for k in audit.keys(i, s, 2)[2:]]
    record = dict(stage=86, partial=True, trial=2, images=count,
                  plan_sha256=audit.PLAN, lock_sha256=audit.LOCK,
                  frames={stem: doc["frames"][stem] for _, _, stem in coords},
                  scores={k: doc["scores"][k] for k in selected},
                  case_sha256={k: doc["case_sha256"][k] for k in selected})
    return (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()


def check_misses(result, links):
    doc = result["document"]
    audit.check(len(links) == 80 and set(links) == set(doc["frames"]) and MISSED_FRAME in links,
                "trial 2 frame coverage")
    for stem, link in links.items():
        mask = audit.bits(link["crc_bits"])
        missed = audit.bits(link["before_bits"]) & ~mask
        expected = 2 if stem == MISSED_FRAME else 0
        audit.check(int(missed.sum()) == link["crc_missed"] == expected, "CRC misses " + stem)
        if not expected:
            continue
        i, s = link["image_index"], link["snr_db"]
        keys = audit.keys(i, s, 2)
        audit.check(keys[1] == stem, "incorrect missed frame")
        codes = audit.first.decode_equal(doc["frames"][stem]["equal"])
        audit.check((codes[0, missed] != codes[1, missed]).all(), "missing received errors")
        for j, key in enumerate(keys[2:], 2):
            audit.check((codes[j, missed] == codes[1, missed]).all(), "changed undetected ID " + key)
            masked_errors = int((codes[j, mask] != codes[0, mask]).sum())
            errors = masked_errors + expected
            audit.check(doc["scores"][key]["errors"] == errors and
                        result["grids"][s][i, j, 0] == errors / 256, "incorrect residual TER " + key)


def verify(folder, images):
    audit.check(type(images) is int and images in (20, 30, 40), "trial 2 coverage")
    folder = Path(folder)
    if images == 40:
        result = audit.verify(folder, 2)
        summary, pin = audit.load_public(folder, "stage86_t2_score_summary")
        audit.check(pin == result["digests"]["score_summary"], "changed score summary")
        doc = dict(result["document"], case_sha256=summary["case_sha256"])
        channel = audit.gen.load(folder, "stage85_phy", audit.channel.PANEL)
        check_misses(result, {r["stem"]: r for r in channel["rows"] if r["trial"] == 2})
    else:
        doc, _ = audit.load_public(folder, f"stage86_t2_i{images}_prefix")
        validate(audit.inputs(folder, 2), doc, 2, images)
    for count in (10, 20, 30):
        path = folder / f"stage86_t2_i{count}_prefix.json"
        if count > images or (count == 30 and images == 40 and not path.exists()):
            continue
        raw = checkpoint(doc, count)
        if count in PINS:
            audit.check(audit.sha(raw) == PINS[count], f"{count}-image checkpoint digest")
        if count != 10 or path.exists():
            audit.check(path.read_bytes() == raw, f"{count}-image checkpoint bytes")
    print(f"Verified stage86 trial 2 continuity from 10 and 20 images through {images} images.")
    if images == 40:
        print("Verified im32_db6_t2: two undetected errors retained in six generations and two votes, "
              "included in all eight TER scores.")
    return dict(PINS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=audit.DEFAULT)
    cli.add_argument("--images", type=int, choices=(20, 30, 40), required=True)
    args = cli.parse_args()
    verify(args.evidence, args.images)
