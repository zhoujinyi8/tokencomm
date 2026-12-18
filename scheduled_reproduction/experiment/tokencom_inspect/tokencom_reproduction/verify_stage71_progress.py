"""Read-only check of active stage68 workers, result arrays and supervisor receipts.

Run during execution to see the verified prefix, or after execution with
--require-complete to require all three final progress files and both stage71
reports. No model, writes or changes to the diagnostic protocol.
"""
import argparse
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_stage71_receiver import (
    ROOT, RUN, PLAN68_SHA, BOUNDARY, audit, check, digest, normalized, verified,
)

CASES = RUN / "stage68_cases"
PHASES = ("clean", "pass1", "pass2")
# Preserved startup attempts precede the s69 supervisor. Their logs are not results.
OLD_LOGS = {
    "stage68_startup_attempt1/clean.stderr.log": "81a1809d2e1334d5de9243bf5352cab740554e3bc39f561fa70b0df3f817e2d1",
    "stage68_cases/clean.stderr.log": "ea9fb66c2fdc6491016d368aef7becdda3bc1fb7ae1fa3b42aa3045667667040",
}


def read_json(path):
    return json.loads(path.read_bytes())


def verify_phase(phase, plan, base, backend, runner, supervisor):
    progress = RUN / f"stage68_{phase}_progress.json"
    final = progress.is_file()
    worker_path = CASES / f"{phase}_worker_ready.json"
    ids = plan["clean"] if phase == "clean" else [
        dict(id=f"case{i:03d}", case_index=i, path=base["cases"][i]["received_path"],
             sha256=base["cases"][i]["received_sha256"]) for i in plan["native_indices"]]
    expected = [f"{phase}_{v['id']}" for v in ids]
    check(len(set(expected)) == len(ids) == (110 if phase == "clean" else 52), "Invalid plan coverage")
    actual = {p.stem for p in CASES.glob(f"{phase}_*.json")
              if p != worker_path and not p.name.endswith(".ready.json")}
    check(actual == set(expected[:len(actual)]), f"{phase} contains a gap or unexpected result")
    if not worker_path.exists():
        check(not actual and not final, f"Results without a worker in {phase}")
        return dict(verified=0, required=len(ids), progress_verified=False)
    worker = read_json(worker_path)
    check(worker["phase"] == phase and worker["backend_sha256"] == backend and
          worker["plan_sha256"] == PLAN68_SHA and worker["pid"] > 0, worker_path)
    rows = []
    for case, name in zip(ids, expected):
        if name not in actual:
            break
        path = CASES / (name + ".json")
        try:
            row = read_json(path)
        except json.JSONDecodeError:
            if not final and name == expected[len(actual)-1]:
                break  # The active worker creates the receipt before closing it.
            raise
        identity = dict(worker, id=case["id"], case_index=case.get("case_index"), input_sha256=case["sha256"])
        check(read_json(path.with_suffix(".ready.json")) == identity and
              all(row[k] == val for k, val in identity.items()), path)
        verified(ROOT / normalized(case["path"]), case["sha256"])
        # A Windows monotonic tick may span a whole early EOF rejection.
        # Keep the measured zero and require a recorded boundary error in that case.
        elapsed = row["elapsed_seconds"]
        check(row["model_state_unchanged"] is True and
              0 <= elapsed < plan["decode_timeout_seconds"] and
              (elapsed > 0 or (row["outcome"] == "boundary_eof"
                               and row.get("error", "").startswith("boundary_eof:"))), path)
        if row["outcome"] == "decoded_finite":
            data = verified(path.with_suffix(".npz"), row["array_sha256"])
            with np.load(io.BytesIO(data), allow_pickle=False) as arr:
                pixels = arr["pixels"]
            check(pixels.shape == (1, 3, 256, 256) and pixels.dtype == np.dtype("<f4") and
                  np.isfinite(pixels).all() and 0 <= pixels.min() <= pixels.max() <= 1 and
                  digest(pixels.tobytes()) == row["pixel_sha256"], path)
        else:
            check(row["outcome"] in BOUNDARY | {"native_exception", "invalid_pixels"}
                  and not row.get("pixel_sha256") and not row.get("array_sha256"), path)
        if phase == "clean":
            check(row["outcome"] == "decoded_finite" and row["reference_exact"] is True and
                  row["pixel_sha256"] == case["expected_pixel_sha256"], path)
        rows.append(row)
    counts = dict(Counter(row["outcome"] for row in rows))
    if final:
        status = read_json(progress)
        check(status["complete"] is True and status["phase"] == phase and status["worker_exit_code"] == 0
              and status["rows"] == len(rows) == len(ids) and status["outcomes"] == counts
              and status["all_model_states_unchanged"] is True and status["plan_sha256"] == PLAN68_SHA
              and status["supervisor_sha256"] == supervisor and status["child_sha256"] == runner
              and status["clean_pixel_hashes_exact"] is (True if phase == "clean" else None), progress)
        stdout = (CASES / f"s69_{phase}.stdout.log").read_text(encoding="utf-8").splitlines()
        observed = [line.split() for line in stdout if line.startswith(phase + " ")]
        expected_lines = [[phase, r["id"], r["outcome"]] + (["True"] if phase == "clean" else []) for r in rows]
        check(observed == expected_lines, f"Mismatch in new stdout for {phase}")
    return dict(verified=len(rows), required=len(ids), outcomes=counts, worker_pid=worker["pid"],
                max_elapsed_seconds=max((v["elapsed_seconds"] for v in rows), default=None),
                zero_tick_eof_rejections=sum(v["elapsed_seconds"] == 0 for v in rows),
                progress_verified=final)


def verify(require_complete=False):
    plan = json.loads(verified(RUN / "stage68_boundary_plan.json", PLAN68_SHA))
    base = json.loads(verified(RUN / "stage67_endpoint_plan.json", plan["base_plan_sha256"]))
    build = json.loads(verified(RUN / "stage68_native_build.json", plan["build_sha256"]))
    overlay = read_json(RUN / "stage68_runtime_overlay.json")
    check(overlay["science_plan_sha256"] == PLAN68_SHA and base["native_indices"] == plan["native_indices"],
          "Runtime overlay does not match the original plan")
    verified(ROOT / "run_stage68_boundary_diagnostic_v2.py", overlay["runner_sha256"])
    supervisor = digest((ROOT / "supervise_stage69_compatibility.py").read_bytes())
    for name, sha in plan["historical_receipt_sha256"].items():
        verified(ROOT / normalized(name), sha)
    verified(ROOT / normalized(plan["checkpoint_path"]), plan["checkpoint_sha256"])
    verified(Path(build["output"]), build["binary_sha256"])
    old_logs = {p: digest((RUN / p).read_bytes()) == expected if (RUN / p).exists() else None
                for p, expected in OLD_LOGS.items()}
    phases = {name: verify_phase(name, plan, base, build["binary_sha256"], overlay["runner_sha256"], supervisor)
              for name in PHASES}
    pids = [v["worker_pid"] for v in phases.values() if "worker_pid" in v]
    check(len(set(pids)) == len(pids), "Expected distinct worker PIDs")
    completed = all(v["progress_verified"] for v in phases.values())
    reports = {}
    for bounded, name in ((False, "stage71_historical_replay.json"), (True, "stage71_bounded_comparison.json")):
        path = RUN / name
        reports[name] = path.is_file()
        if path.is_file():
            check(read_json(path) == audit(bounded), f"Stage71 recomputation differs for {name}")
    if require_complete:
        check(completed and all(reports.values()), "Incomplete progress or missing stage71 report")
    return dict(phases=phases, completed=completed, history_files_verified=len(plan["historical_receipt_sha256"]),
                stage71_recomputed=reports, preserved_old_log_hashes_match=old_logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    print(json.dumps(verify(parser.parse_args().require_complete), indent=2))
