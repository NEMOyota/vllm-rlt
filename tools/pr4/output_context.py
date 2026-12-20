"""Compare free generation across and within the three Study 03 services."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

from aggregate import ROOT, W, WA, emit, load
from repeatability import outputs


def read_runs(runs):
    """Check the archived order and retain only in-memory text for comparisons."""
    plans = json.loads(
        (Path(__file__).parent / "plans/community-inputs.json").read_bytes()
    )
    results = {}
    for case in W:
        plan = plans[case]
        for arm in WA:
            for rep in range(3):
                path = runs / f"main-{arm}" / f"{case}-r{rep + 1}"
                mark = json.loads((path / "evidence.json").read_bytes())
                assert (mark["workload"], mark["arm"], mark["rep"]) == (case, arm, rep)
                sig, out = outputs(path)
                assert sig == (
                    plan["sha256"],
                    plan["text_sha"],
                    tuple(plan["input_lens"]),
                )
                assert len(out) == plan["count"]
                results[case, arm, rep] = out
    return plans, results


def extract(runs):
    plans, values = read_runs(runs)
    prefixes = []
    for case in W:
        for rep in range(3):
            before, after = (values[case, arm, rep] for arm in ("F", "G2"))
            for i, ((f, nf), (g, ng)) in enumerate(zip(before, after, strict=True)):
                if (f, nf) == (g, ng):
                    continue
                shared = next(
                    (j for j, (a, b) in enumerate(zip(f, g)) if a != b),
                    min(len(f), len(g)),
                )
                prefixes.append(
                    dict(
                        workload=case,
                        rep=rep,
                        request=i,
                        common_prefix_characters=shared,
                        text_different=int(f != g),
                        F_tokens=nf,
                        G2_tokens=ng,
                    )
                )
    concurrency = []
    for x, y in combinations(W, 2):
        if plans[x]["sha256"] != plans[y]["sha256"]:
            continue
        for k in ("text_sha", "input_lens", "ignore_eos", "out_cap"):
            assert plans[x][k] == plans[y][k]
        for arm in WA:
            counts = [
                sum(
                    a != b
                    for a, b in zip(values[x, arm, r], values[y, arm, r], strict=True)
                )
                for r in range(3)
            ]
            concurrency.append(
                dict(
                    arm=arm,
                    first=x,
                    second=y,
                    pairs=3 * plans[x]["count"],
                    changed=sum(counts),
                    round1=counts[0],
                    round2=counts[1],
                    round3=counts[2],
                )
            )
    return prefixes, concurrency


def summarize(root, prefixes):
    repeated = {(r["workload"], r["arm"]): r for r in load(root / "repeatability.csv")}
    compared = {
        (r["workload"], r["reference"], r["arm"]): r
        for r in load(root / "paired-stability.csv")
    }
    # Cross-check the identity of every mismatched pair against the original export.
    keys = set(
        (r["workload"], int(r["rep"]), int(r["request"]))
        for r in load(root / "differences.csv")
        if r["workload"] in W and r["ref"] == "F" and r["arm"] == "G2"
    )
    assert len(prefixes) == len(keys)
    assert keys == {(r["workload"], int(r["rep"]), int(r["request"])) for r in prefixes}
    groups = {
        "All": W,
        "W1-W5": [k for k in W if not k.startswith(("W6-", "W7-"))],
        "W6-W7": [k for k in W if k.startswith(("W6-", "W7-"))],
        "C1": [k for k in W if "-c1-" in k],
    }
    groups.update(
        {f"W{i}": [k for k in W if k.startswith(f"W{i}-")] for i in range(1, 8)}
    )
    groups.update({k: [k] for k in W})
    rows = []
    for label, cases in groups.items():
        fg = [compared[k, "F", "G2"] for k in cases]
        positions = sum(int(r["positions"]) for r in fg)
        row = dict(group=label, positions=positions, pairs=3 * positions)
        for arm in WA:
            row[arm + "_within"] = sum(
                int(repeated[k, arm][field])
                for k in cases
                for field in ("different_r1_r2", "different_r1_r3", "different_r2_r3")
            )
        for a, b in combinations(WA, 2):
            row[a + "_" + b] = sum(
                int(compared[k, a, b]["different_total"]) for k in cases
            )
        stable = sum(int(r["stable_but_distinct"]) for r in fg)
        row.update(
            both_stable=sum(int(r["stable_within_both"]) for r in fg),
            stable_different=stable,
            variable_pairs=row["F_G2"] - 3 * stable,
            length_different=sum(int(r["length_different_total"]) for r in fg),
        )
        sub = [r for r in prefixes if r["workload"] in cases]
        assert len(sub) == row["F_G2"]
        assert (
            sum(int(r["F_tokens"]) != int(r["G2_tokens"]) for r in sub)
            == row["length_different"]
        )
        shared = [
            int(r["common_prefix_characters"]) for r in sub if int(r["text_different"])
        ]
        row["median_prefix_chars"] = median(shared) if shared else ""
        for n in (1, 8, 32, 64, 128, 256, 512, 1024):
            row[f"different_by_{n}_chars"] = sum(v < n for v in shared)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="?", type=Path, default=ROOT)
    p.add_argument("--runs", type=Path, help="Optional original runs directory")
    args = p.parse_args()
    if not __debug__:
        p.error("Run without -O to enable data checks.")
    if args.runs:
        prefixes, concurrency = extract(args.runs)
    else:
        prefixes = load(args.data / "output-prefixes.csv")
    rows = summarize(args.data, prefixes)
    if args.runs:
        emit(args.data / "output-prefixes.csv", prefixes)
        emit(args.data / "same-input-concurrency.csv", concurrency)
    emit(args.data / "output-context.csv", rows)
    print(rows[0])


if __name__ == "__main__":
    main()
