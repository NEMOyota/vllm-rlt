"""Check replication of a historical token flip under native C4 and C8 controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from round5_native import analyze
from round5_tensor import metrics
from round5_three_arm import compare_steps, native_steps


def read(path):
    return json.loads(path.read_bytes())


def attribute(c4, c8, row):
    target = read(Path(__file__).parent / "results/round5-design/history.json")["targets"][str(row)]
    index = target["index"]
    n4 = "n1c4" if row == 1 else "n2c4"
    if c4.resolve() == c8.resolve():
        raise ValueError("independent attempts required")
    if read(c4 / "identity.json") != read(c8 / "identity.json") or read(
        c4 / "round5-prompts.json"
    ) != read(c8 / "round5-prompts.json"):
        raise ValueError("runtime identity or prompts differ")
    if read(c4 / "launch.json")["git"] != read(c8 / "launch.json")["git"]:
        raise ValueError("different native diagnostic revisions")
    observations = []
    vectors = []
    fixed_modes = set()
    for directory, case, cohort in (
        (c4, n4, [0, 1, 2, 3] if row == 1 else [0, 1, 2, 4]),
        (c8, "c8", list(range(8))),
    ):
        result = analyze(directory)
        if result["status"] != "NATIVE_INPUTS_REPEAT":
            return dict(status="UNMATCHED_GEOMETRY", case=case)
        plans = read(directory / "waves.json")
        records = []
        vs = []
        for suffix in ("cap", "rep1", "rep2", "rep3"):
            wave = case + suffix
            if plans[wave]["rows"] != cohort:
                raise ValueError("wrong cohort")
            fixed_modes.add(plans[wave].get("fixed", False))
            record = result["targets"][wave][str(row)]
            if len(record["prefix"]) != index:
                raise ValueError("wrong target position")
            records.append(record)
            vs.append(np.load(directory / record["file"], allow_pickle=False))
        observations.append(records)
        vectors.append(vs)
    if len(fixed_modes) != 1:
        raise ValueError("mixed sampler modes")
    prefixes = [tuple(r["prefix"]) for arm in observations for r in arm]
    target_tokens = [arm[0]["chosen"] for arm in observations]
    stable = all(
        all(np.array_equal(v.view("u4"), arm[0].view("u4")) for v in arm) for arm in vectors
    )
    original = read(Path(__file__).parent / "results/round5-design/history.json")["round4_natural"][
        "8"
    ][row]
    common = original["reference"][:index]
    if common != original["received"][:index]:
        raise ValueError("historical prefixes differ before target")
    matched = all(p == tuple(common) for p in prefixes)
    first_geometry_difference = compare_steps(
        native_steps(c4, n4 + "cap", row, 127 + index),
        native_steps(c8, "c8cap", row, 127 + index),
    )
    status = "NOT_REPRODUCED"
    if not matched:
        status = "UNMATCHED_HISTORY"
    elif not stable:
        status = "NATIVE_CONTROL_UNSTABLE"
    elif set(target_tokens) == set(target["natural_tokens"]):
        status = (
            "NATIVE_BATCH_SENSITIVE"
            if first_geometry_difference
            else "NATIVE_DIFFERENCE_WITHOUT_GEOMETRY_EVIDENCE"
        )
    return dict(
        status=status,
        row=row,
        index=index,
        first_geometry_difference=first_geometry_difference,
        chosen_c4_c8=target_tokens,
        expected_pair=target["natural_tokens"],
        matched_historical_prefix=matched,
        exact_vector_repeat=stable,
        computed_samples_per_cohort=4,
        logits=metrics(vectors[0][0], vectors[1][0], "float32", logits=True),
        scope="Native cohort experiment only; the historical physical schedule is unavailable.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c4", type=Path)
    parser.add_argument("c8", type=Path)
    parser.add_argument("--row", required=True, choices=(1, 4), type=int)
    args = parser.parse_args()
    print(json.dumps(attribute(args.c4, args.c8, args.row), indent=2))
