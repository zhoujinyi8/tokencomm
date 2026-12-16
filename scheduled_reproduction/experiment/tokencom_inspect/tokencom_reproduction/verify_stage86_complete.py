"""Read-only reconstruction of the final Stage 86 generation audit.

Run python verify_stage86_complete.py --evidence ../../../evidence in the
public snapshot. The JSON records allow replaying the receipt and count
checks. Neural inference and direct inspection of source IDs require the
private inputs. Trial zero belongs to Stage 84 and stays outside this audit.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import verify_stage86_receipts as receipts
from verify_stage84_generation import SEEDS, SNRS, check, load, pin, steps
from verify_stage84_controls import DEFAULT, sha


TRIALS = (1, 2, 3, 4)
MODES = (0, 1)


def encoded(record):
    """Use the generator's indented field order and single trailing LF."""
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode("utf-8")


def reconstruct(images_sha256, links, documents):
    """Combine four previously verified public draws in generation order."""
    check(set(documents) == set(TRIALS) and len(links) == 320, "incomplete follow-up draws")
    hashes, probes, missed = {}, [], {}
    balanced = Counter()
    seen = set()
    extra = empty = per_mode = votes = 0
    for t in TRIALS:
        doc = documents[t]
        frames, scores = doc["frames"], doc["scores"]
        stems = {f"im{i:02d}_db{s}_t{t}" for i, s in product(range(40), SNRS)}
        check(doc["trial"] == t and set(frames) == stems and stems <= links.keys(),
              f"reception coverage in draw {t}")
        check(len(scores) == 640, f"score count in draw {t}")
        for i, s in product(range(40), SNRS):
            stem = f"im{i:02d}_db{s}_t{t}"
            link = links[stem]
            rows = frames[stem]["generated"]
            n = steps(link["crc_masked"])
            missed[stem] = link["crc_missed"]
            # Steps are fixed by the CRC mask for both modes and all seeds.
            per_mode += len(SEEDS)*n
            empty += 0 if n else len(SEEDS)*len(MODES)
            check(len(rows) == 6, "generation count " + stem)
            # Public frame columns use mode-major order. The runner instead
            # emits both modes of one seed before advancing to the next seed.
            for z, m in product(SEEDS, MODES):
                key = f"{stem}_seed{z}_c{m}"
                check(key in rows and key in scores, "missing generation " + key)
                row = rows[key]
                check((row["key"], row["trial"], row["image_index"], row["snr_db"],
                       row["seed"], row["class_mode"]) == (key, t, i, s, z, m),
                      "changed coordinate " + key)
                probe = n > 0 and (t, s) not in seen
                check(row["probe_999_exact"] is (True if probe else None), "probe order " + key)
                if probe:
                    seen.add((t, s))
                    probes.append(key)
                    extra += n
                check(row["steps"] == n and row["unmasked_errors"] == missed[stem],
                      "mask or missed ID count " + key)
                digest = sha(encoded(row))
                check(scores[key]["role"] == "generated" and scores[key]["parents"] == [digest],
                      "generation digest " + key)
                hashes[key] = digest
                balanced[t, s, z, m] += 1
            for m in MODES:
                key = f"{stem}_vote_c{m}"
                parents = [link["phy_sha256"]] + [hashes[f"{stem}_seed{z}_c{m}"] for z in SEEDS]
                check(key in scores and scores[key]["role"] == "unanimous" and
                      scores[key]["parents"] == parents, "vote parents " + key)
                votes += 1

    check(balanced == {k: 40 for k in product(TRIALS, SNRS, SEEDS, MODES)} and
          len(hashes) == 1920 and votes == 640, "unbalanced SNR, seed or class mode")
    check(len(probes) == 8 and sum(missed.values()) == 2, "probe or CRC miss total")
    fresh = len(hashes) - empty
    return dict(stage=86, complete=True, all_checks_passed=True, plan_sha256=receipts.PLAN,
                analysis_plan_sha256=receipts.ANALYSIS, trials=list(TRIALS), completed_cases=len(hashes),
                case_sha256=hashes, physical_receptions=len(missed), paired_coordinates=len(hashes)//2,
                probe_999_exact=len(probes), probe_keys=probes, unmasked_edits=0,
                crc_missed_input_ids=sum(missed.values()), retained_unmasked_errors=6*sum(missed.values()),
                empty_crc_passthrough=empty, fresh_cases=fresh,
                reported_conditioned_steps=per_mode, reported_dropped_steps=per_mode,
                probe_steps=extra, decoding_calls=fresh+len(probes), transformer_calls=2*per_mode+extra,
                runner_sha256=receipts.RUNNER, images_sha256=pin(images_sha256),
                phy_manifest_sha256=receipts.channel.PANEL)


def verify(folder=DEFAULT):
    folder = Path(folder)
    raw = (folder/"stage86_token_audit.json").read_bytes()
    plan = load(folder, "stage86_plan", receipts.PLAN)
    phy = load(folder, "stage85_phy", receipts.channel.PANEL)
    reference, _ = receipts.first.verify(folder)
    check(reference["images"] == 40 and reference["seeds"] == list(SEEDS) and
          reference["repetitions_per_snr"] == 1 and reference["physical_receptions"] == 80 and
          reference["new_generations"] == 480 and reference["unanimous_outputs"] == 160,
          "Stage 84 reference draw")
    documents = {t: receipts.verify(folder, t)["document"] for t in TRIALS}
    audit = reconstruct(plan["images_sha256"], {r["stem"]: r for r in phy["rows"]}, documents)
    check(raw == encoded(audit), "full Stage 86 audit bytes or generation hashes")
    print("Verified stage86 complete audit: 1920 generations, 640 unanimous outputs, 2560 score receipts.")
    print("Stage86 token audit SHA-256", sha(raw))
    print("Including trial 0: 40 images, 5 draws per SNR, 3 seeds per frame, 400 frames, "
          "2400 generations, 800 unanimous outputs.")
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=DEFAULT)
    verify(cli.parse_args().evidence)
