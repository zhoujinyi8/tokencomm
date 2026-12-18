"""Independent file and token audit of the frozen single-reception TokCom probe.

Run --check-inputs before the replay for a lightweight check (skips model files).
Run without flags afterwards to stream both weight files and verify the results.
No Torch import, inference, network access or execution of the replay script.
"""
import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
SRC = ROOT.parents[1] / "tokencom_official_reference"
PLAN_SHA = "e4f98a083325b49a73ee26dcce244fe6ac8fd86681e6401ba5d135ecfda612bd"
MAP_SHA = "c463d298c7c946c457966af37b5812aa35ea6fa3a7eff5e4c5f91a7b3d7e10d1"
KEY = "snr0_image00_trial0"
ARMS = ("original", "shifted_reference", "next_seed")
OLD = "receiver_crc_with_cmi"


def check(value, name):
    if not value:
        raise ValueError(f"Stage76 mismatch: {name}")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def arr_sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    if expected:
        check(hashlib.sha256(data).hexdigest() == expected, path)
    return json.loads(data)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        check(len(set(data.files)) == len(data.files), path)
        return {k: data[k] for k in data.files}


def check_ids(x, name):
    check(x.shape == (256,) and x.dtype.kind in "iu" and 0 <= x.min() <= x.max() < 1024, name)


def inspect_sources(plan, params):
    """Check non-comment reads and the fixed call site in the hash-pinned sources."""
    script = ROOT / "stage76_tokcom_replay.py"
    check(sha(script) == plan["runner_sha256"], script)
    check(sha(ROOT / "cache_stage26_official_tokens.py") == plan["encoder_sha256"], "encoder")
    for filename, expected in plan["author_sha256"].items():
        check(sha(SRC / filename) == expected, filename)
    author = ast.parse((SRC / "Trainer/vit.py").read_text(encoding="utf-8"))
    fn, = (n for n in ast.walk(author) if isinstance(n, ast.FunctionDef) and n.name == "GenDecoding")
    reads = sorted(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Name)
                   and n.id == "orig_code" and isinstance(n.ctx, ast.Load))
    image_line, = (n.lineno for n in ast.walk(fn) if isinstance(n, ast.Assign)
                   and ast.unparse(n.value) == "self.ae.decode_code(_code)" and ast.unparse(n.targets[0]) == "x")
    check(len(reads) == 2 and min(reads) > image_line, "reference consumption in author source")
    runner = ast.parse(script.read_text(encoding="utf-8"))
    call, = (n for n in ast.walk(runner) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Attribute) and n.func.attr == "GenDecoding")
    keywords = {v.arg: ast.unparse(v.value) for v in call.keywords}
    check(keywords == {"init_code": "initial", "_mask": "mask.clone()", "orig_code": "ref.clone()",
                       "nb_sample": "1", "labels": "torch.tensor([label])", "w": "1",
                       None: "load(PARAMS)['generation_parameters']"}, "GenDecoding inputs")
    loop, = (n for n in ast.walk(runner) if isinstance(n, ast.For) and ast.unparse(n.target) == "cond")
    statements = [ast.unparse(node) for node in loop.body if node.lineno < call.lineno]
    check(all(s in statements for s in ["ref = (tx + cond['offset']) % 1024",
          "torch.manual_seed(cond['seed'])", "np.random.seed(cond['seed'])",
          "initial = rx.clone()", "initial[mask] = 1024"]), "fixed mask, input or RNG")
    check(params["class_modes"]["with_cmi"] == 1, "class mode")
    label_map = ROOT / "evaluate_stage9_pretrained_maskgit.py"
    check(sha(label_map) == MAP_SHA, "class mapping changed since independent inspection")
    mapping, = (ast.literal_eval(n.value) for n in ast.parse(label_map.read_text(encoding="utf-8")).body
                if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "IMAGENET_CLASS_IDS")
    return mapping, dict(generated_image_line=image_line, orig_code_read_lines=reads,
                         reference_read_only_after_generated_image=True,
                         class_mapping_sha256=MAP_SHA, mapping_pinned_by_replay_plan=False)


def check_encoder(plan, mapping):
    old = arrays(RUN / "stage26_official_demo_tokens.npz")
    new = arrays(RUN / "stage76_restored_vq_tokens.npz")
    ids = new["tokens"]
    meta = json.loads(new["metadata"].item())
    check(meta == json.loads(old["metadata"].item()) and plan["source_and_metadata_equal"] is True,
          "VQ metadata")
    check(np.array_equal(ids, old["tokens"]) and ids.shape == (10, 256) and ids.dtype == old["tokens"].dtype
          == np.dtype("<i4") and ids.size == plan["matching_ids"] and arr_sha(ids) == plan["token_array_sha256"],
          "restored encoder output")
    check(meta["vqgan_sha256"] == plan["weights"]["pretrained/official_tokcom/last.ckpt"], "VQ identity")
    data = ROOT / "data/imagenette_stage5"
    val = [json.loads(v) for v in (data / "val.jsonl").read_bytes().splitlines()]
    check(len(meta["selected_indices"]) == len(meta["rows"]) == plan["encoder_images"] == 10, "development set")
    for i, (index, row) in enumerate(zip(meta["selected_indices"], meta["rows"])):
        check_ids(ids[i], i)
        rec = val[index]
        check(index == row["source_index"] == next(j for j, r in enumerate(val) if r["label"] == i), i)
        check(i == row["label"] == rec["label"] and rec["answer"].casefold() == row["class_name"].casefold(), i)
        check(sha(data / rec["image"]) == rec["sha256"] == row["image_sha256"], i)
        check(row["token_min"] == ids[i].min() and row["token_max"] == ids[i].max(), i)
    source = meta["rows"][0]
    check(source["class_name"] == "tench" and mapping[source["class_name"]] == 0, "class label")
    return ids[0], source["image_sha256"], mapping[source["class_name"]]


def check_trace(received, params, source_sha, tx):
    """Rebuild the CRC mask independently from first attempts and inverse permutation."""
    rand = read(RUN / "stage59_randomized_packetization_plan.json", params["source_randomization_plan_sha256"])
    p = np.asarray(rand["permutations"][0]["permutation"])
    check(np.array_equal(np.sort(p), np.arange(256)), "permutation")
    path = RUN / "stage61_packet_arq" / (KEY + ".json")
    frame = read(path, received["source_arq_case_sha256"].item())
    check(frame["source_sha256"] == source_sha and frame["plan_sha256"] == params["source_arq_plan_sha256"],
          "source ARQ experiment")
    check(sha(path.with_suffix(".npz")) == received["source_trace_arrays_sha256"].item()
          == frame["trace_arrays_sha256"], "packet arrays")
    trace = arrays(path.with_suffix(".npz"))
    rx = trace["trace_received"][0]
    sent = tx[p].reshape(4, 64).T
    check(np.array_equal(trace["transmitted_packets"], sent), "packetized IDs")
    crc = ~trace["trace_crc_valid"][0].astype(bool)
    oracle = np.any(rx != sent, axis=1)
    check(np.array_equal(received["received"][p], rx.T.reshape(-1)) and
          np.array_equal(received["received"], trace["final_single_pass_padded"]), "first reception")
    for key, flags in (("crc_token_mask", crc), ("oracle_token_mask", oracle)):
        check(received[key].dtype == np.bool_ and np.array_equal(received[key][p], np.tile(flags, 4)), key)
    check(not np.array_equal(crc, oracle), "selected input cannot distinguish the two masks")
    return dict(crc_failed_packets=int(crc.sum()), oracle_failed_packets=int(oracle.sum()),
                crc_mask_from_saved_first_attempt_flags=True, crc_recomputed_from_wire_bits=False)


def expected_steps(mask_count, cfg):
    check(cfg == dict(step=32, sm_temp=1.3, randomize="linear", r_temp=7, sched_mode="arccos"), "sampling options")
    # Reconstruct the author's arccos schedule. A step removes min(k, remaining) entries.
    q = np.arccos(np.linspace(1, 0, cfg["step"], dtype=np.float32)) / (np.pi * .5)
    schedule = np.maximum(1, np.rint(q / q.sum() * 256).astype(int))
    schedule[-1] += 256 - schedule.sum()
    return int(np.searchsorted(schedule.cumsum(), mask_count) + 1)


def inspect_inputs(skip_weights):
    plan = read(RUN / "stage76_replay_plan.json", PLAN_SHA)
    check(plan["stage"] == 76 and plan["key"] == KEY, "plan")
    pins = plan["input_hashes"]
    for filename, expected in pins.items():
        check(sha(RUN / filename) == expected, filename)
    name = "stage61_matched_padded_recovery_plan.json"
    params = read(RUN / name)
    for filename, expected in params["input_sha256"].items():
        if filename in plan["weights"]:
            check(expected == plan["weights"][filename], filename)
            if skip_weights:
                continue
        check(sha(ROOT / filename) == expected, filename)
    check(len(plan["weights"]) == 2 and set(plan["weights"]) <= set(params["input_sha256"]), "weights")
    seed = params["generation_seed"]
    check(plan["conditions"] == [dict(name=arm, offset=offset, seed=seed + extra)
          for arm, offset, extra in zip(ARMS, (0, 1, 0), (0, 0, 1))], "arm definitions")
    mapping, source_info = inspect_sources(plan, params)
    tx, source_sha, label = check_encoder(plan, mapping)
    hpath = RUN / "stage62_matched_recovery" / (KEY + ".json")
    history = read(hpath)
    lock = read(RUN / "stage62_matched_recovery_lock.json", history["lock_sha256"])
    ledger = read(RUN / "stage62_matched_recovery_progress.json")
    check(ledger["case_sha256"][hpath.name] == pins[hpath.relative_to(RUN).as_posix()]
          and lock["plan_sha256"] == ledger["plan_sha256"] == pins[name] and
          history["lock_sha256"] == ledger["lock_sha256"], "stage62 ledger")
    input_audit = read(RUN / "stage61_matched_padded_input_audit.json", lock["input_audit_sha256"])
    phy_path = RUN / "stage61_matched_padded_inputs" / (KEY + ".npz")
    data = arrays(phy_path)
    check(data["lock_sha256"].item() == input_audit["lock_sha256"] and
          data["plan_sha256"].item() == input_audit["plan_sha256"] == pins[name] and
          input_audit["case_sha256"][phy_path.name] == history["source_phy_sha256"] ==
          pins[phy_path.relative_to(RUN).as_posix()], "PHY lock")
    for key, val in (("snr_db", 6.), ("image_index", 0), ("trial", 0)):
        check(data[key].item() == history[key] == val, key)
    check(data["source_image_sha256"].item() == source_sha == history["source_sha256"], "first source")
    trace = check_trace(data, params, source_sha, tx)
    rx, mask = data["received"], data["crc_token_mask"]
    check_ids(rx, "received IDs")
    check(np.array_equal(data["transmitted"], tx) and int(mask.sum()) == history["masked_tokens"]["receiver_crc"]
          and int(data["oracle_token_mask"].sum()) == history["masked_tokens"]["oracle"], "mask or transmitted IDs")
    check(sha(hpath.with_suffix(".npz")) == history["latent_sha256"], "historical IDs")
    latent = arrays(hpath.with_suffix(".npz"))
    previous = latent[OLD]
    old_row, = (r for r in history["rows"] if r["path"] == OLD)
    check_ids(previous, OLD)
    steps = expected_steps(mask.sum(), params["generation_parameters"])
    check(np.array_equal(latent["direct"], rx) and np.array_equal(latent["ideal_correct_tokens"], tx) and
          np.array_equal(previous[~mask], rx[~mask]) and old_row["correct_tokens"] == np.sum(previous == tx)
          and old_row["whole_image_ter"] == np.mean(previous != tx) and old_row["steps"] == steps, OLD)
    initial = np.where(mask, 1024, rx).astype("<i8")
    arm_inputs = {}
    for cond in plan["conditions"]:
        ref = ((tx + cond["offset"]) % 1024).astype("<i8")
        arm_inputs[cond["name"]] = dict(initial_int64_sha256=arr_sha(initial), mask_bool_sha256=arr_sha(mask),
            reference_int64_sha256=arr_sha(ref), label=label, w=1, seed=cond["seed"],
            generation_parameters=params["generation_parameters"])
    base, shifted, fresh = arm_inputs.values()
    check([k for k in base if base[k] != shifted[k]] == ["reference_int64_sha256"] and
          [k for k in base if base[k] != fresh[k]] == ["seed"], "reconstructed arm inputs")
    info = dict(stage=76, audit_sha256=sha(Path(__file__)), plan_sha256=PLAN_SHA,
                source_checks=source_info, trace=trace, expected_steps=steps, matching_encoder_ids=2560,
                source_images_checked=10, full_weight_hashes_rechecked=not skip_weights,
                historical_psnr_raw=old_row["psnr_raw"], reconstructed_call_inputs=arm_inputs,
                input_errors=int(np.sum(rx != tx)), masked_positions=int(mask.sum()),
                input_unmasked_errors=int(np.sum((rx != tx) & ~mask)),
                runtime_call_arguments_recorded=False, numeric_pixels_recorded=False,
                pixel_hashes_recomputed=False, raw_psnr_recomputed=False,
                no_independent_model_forward=True, single_development_case_only=True,
                full_paper_reproduction_complete=False)
    return info, plan, tx, rx, mask, previous


def score_ids(arr, cond, tx, rx, mask, previous):
    check_ids(arr, cond["name"])
    check(arr.dtype == np.dtype("<i4") and np.array_equal(arr[~mask], rx[~mask]), "unmasked ID or dtype")
    ref = (tx + cond["offset"]) % 1024
    hits = int(np.sum(arr[mask] == ref[mask]))
    true_hits = int(np.sum(arr[mask] == tx[mask]))
    wrong = int(np.sum(arr != tx))
    result = dict(**cond, generated_id_sha256=arr_sha(arr), masked_positions=int(mask.sum()),
                  correct_masked_against_supplied_reference=hits, correct_masked_against_true_ids=true_hits,
                  residual_wrong_against_true_ids=wrong, changed_ids_vs_historical=int(np.sum(arr != previous)),
                  reference_ter_af=hits / 256)
    extra = dict(residual_token_error_rate=wrong / 256, true_accuracy_within_mask=true_hits / int(mask.sum()),
                 erroneous_unmasked_positions=int(np.sum(arr[~mask] != tx[~mask])))
    return result, extra


def verify_outputs(info, plan, tx, rx, mask, previous):
    summary = RUN / "stage76_replay_summary.json"
    archive = RUN / "stage76_probe_ids.npz"
    report, saved = read(summary), arrays(archive)
    check(set(saved) == set(ARMS) and len(report["rows"]) == 3, "arm coverage")
    digests = {p.name: sha(p) for p in (summary, archive)}
    verified_rows = {}
    for cond, row in zip(plan["conditions"], report["rows"]):
        arm = cond["name"]
        path = RUN / f"stage76_case_{arm}.json"
        check(read(path) == row, path)
        digests[path.name] = sha(path)
        values, metrics = score_ids(saved[arm], cond, tx, rx, mask, previous)
        check(all(row[key] == value for key, value in values.items()), f"{arm} counts, seed, offset or IDs")
        check(row["steps"] == info["expected_steps"] and math.isfinite(row["psnr_raw"])
              and re.fullmatch("[a-f0-9]{64}", row["pixel_sha256"]), f"{arm} image receipt")
        verified_rows[arm] = dict(**values, **metrics, recorded_psnr_raw=row["psnr_raw"],
                                  recorded_pixel_sha256=row["pixel_sha256"])
    original, shifted, fresh = report["rows"]
    a, b, c = (saved[k] for k in ARMS)
    fields = dict(stage=76, plan_sha256=PLAN_SHA, encoder_matching_ids=2560, both_pretrained_hashes_exact=True,
                  author_sources_exact=True, historical_generated_ids_exact=bool(np.array_equal(a, previous)),
                  historical_psnr_delta=original["psnr_raw"] - info["historical_psnr_raw"],
                  shifted_reference_same_ids=bool(np.array_equal(a, b)),
                  shifted_reference_same_pixels=original["pixel_sha256"] == shifted["pixel_sha256"],
                  shifted_reference_changed_reported_statistic=original["reference_ter_af"] != shifted["reference_ter_af"],
                  seed_changed_ids=int(np.sum(a != c)), scope=plan["scope"], single_example_only=True,
                  original_mask_is_crc=True, class_side_information_supplied=True, full_paper_reproduction_complete=False)
    for key, value in fields.items():
        check(report[key] == value and type(report[key]) is type(value), key)
    for i, first in enumerate(report["rows"]):
        for second in report["rows"][i+1:]:
            if first["pixel_sha256"] == second["pixel_sha256"]:
                check(abs(first["psnr_raw"] - second["psnr_raw"]) <= 1e-6, "same pixels, different PSNR")
    info.update(receipt_sha256=digests, integrity_passed=True, token_metrics_recomputed=True,
                pixel_digest_comparison_only=True, verified_rows=verified_rows,
                historical_ids_exact=fields["historical_generated_ids_exact"],
                historical_psnr_delta=fields["historical_psnr_delta"],
                shifted_reference_changed_ids=int(np.sum(a != b)),
                shifted_reference_same_recorded_pixel_hash=fields["shifted_reference_same_pixels"],
                seed_changed_ids=fields["seed_changed_ids"], seed_changed_recorded_pixel_hash=(
                    original["pixel_sha256"] != fresh["pixel_sha256"]),
                interpretation="The returned TER_af is masked matches to the supplied reference divided by 256. "
                    "Residual token error uses all 256 true transmitted IDs. Calls are reconstructed from pinned "
                    "source and inputs. The run did not retain invocation tensors or raw images. Pixel digests "
                    "and PSNR can only be cross-checked between receipts. No general seed or quality claim.")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    inspected = inspect_inputs(skip_weights=args.check_inputs)
    if args.check_inputs:
        print(json.dumps(inspected[0], indent=2))
    else:
        outcome = verify_outputs(*inspected)
        target = RUN / "stage76_tokcom_audit.json"
        target.write_text(json.dumps(outcome, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(outcome, indent=2, allow_nan=False))
