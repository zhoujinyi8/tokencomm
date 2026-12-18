"""Use the original stage81 oracle-capable scorer for stage83 oracle_with_cmi.

The scoring lock records the actual scorer's digest, not this entry point's.
Check the extra class fields and current plan before delegating. As in stage81,
--check-inputs and --verify-only never load the neural network for inference.
"""
import argparse
from pathlib import Path

import run_stage83_multiseed as runner
import score_stage81 as engine


SCORER = "133d02ac5826d3aa6700af3b8b1e59063ed39786c74cd5551b9233c2f549c98f"


def verify_receipts(plan, digest):
    frames = {}
    count = 0
    for index, case in enumerate(plan["cases"]):
        path = runner.OUT / (case["key"] + ".json")
        if not path.exists():
            continue
        stem = case["stem"]
        if stem not in frames:
            frames[stem] = runner.frame(case)
        shard = (index // 2) % 3
        engine.check(runner.completed(path, case, digest, shard, frames[stem]), "missing class receipt")
        count += 1
    return count


def execute(check_inputs=False, verify_only=False, follow=False):
    engine.check(int(check_inputs) + int(verify_only) + int(follow) <= 1, "choose one mode")
    engine.check(engine.sha(Path(engine.__file__)) == SCORER, "scoring implementation changed")
    plan, digest = runner.read_plan()
    base = engine.load(runner.control.BASE, runner.control.BASE_SHA)
    engine.check(engine.check_plan(plan, base, 83) == runner.ARM and plan["class_mode"] == 1,
                 "expected supplied-class oracle arm")
    n = verify_receipts(plan, digest)
    if verify_only:
        engine.check(n == plan["expected_cases"], "incomplete class panel")
    engine.execute(stage=83, follow=follow, verify_only=verify_only, check_inputs=check_inputs)
    engine.check(engine.sha(runner.PLAN) == digest, "plan changed during scoring")
    if follow:
        engine.check(verify_receipts(plan, digest) == plan["expected_cases"], "incomplete class panel")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--follow", action="store_true")
    modes.add_argument("--check-inputs", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    execute(**vars(cli.parse_args()))
