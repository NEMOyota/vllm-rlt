"""Locate the input positions for which both F and G2 repeat but disagree.

Compare all three repetitions on each of the three services.
No prompts, generated text, or matching partial text are written.
"""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import takewhile
from pathlib import Path

from repeatability import outputs
from aggregate import W, ROOT, load


def signature(result):
    return sha256(result[0].encode()).hexdigest()


def summarize(runs, dest):
    output = dest / "repeat-differences.csv"
    rows = []
    counts = Counter()
    stable_triples = []
    official = {
        r["workload"]: r
        for r in load(dest / "paired-stability.csv")
        if r["reference"] == "F" and r["arm"] == "G2"
    }
    assert set(official) == set(W)
    for key in W:
        runs_per_arm = {}
        sigs = set()
        for arm in ("A", "F", "G2"):
            trials = []
            for rep in (1, 2, 3):
                sig, values = outputs(runs / ("main-" + arm) / (key + "-r" + str(rep)))
                sigs.add(sig)
                trials.append(values)
            runs_per_arm[arm] = list(zip(*trials, strict=True))
        assert len(sigs) == 1
        stable = different = 0
        groups = Counter()
        for i, (a, f, g) in enumerate(zip(*runs_per_arm.values(), strict=True)):
            if len(set(f)) > 1 or len(set(g)) > 1:
                continue
            stable += 1
            if len(set(a)) == 1:
                group = (
                    "all_equal"
                    if a[0] == f[0] == g[0]
                    else "A_F"
                    if a[0] == f[0]
                    else "A_G2"
                    if a[0] == g[0]
                    else "F_G2"
                    if f[0] == g[0]
                    else "all_distinct"
                )
                groups[group] += 1
            if f[0] == g[0]:
                continue
            different += 1
            same_f, same_g = a.count(f[0]), a.count(g[0])
            pattern = (
                "both seen"
                if same_f and same_g
                else "F only"
                if same_f
                else "G2 only"
                if same_g
                else "neither seen"
            )
            counts[pattern] += 1
            counts["native stable"] += int(len(set(a)) == 1)
            prefix = sum(
                1 for _ in takewhile(lambda p: p[0] == p[1], zip(f[0][0], g[0][0]))
            )
            rows.append(
                dict(
                    workload=key,
                    request_index_zero_based=i,
                    input_tokens=sig[2][i],
                    F_output_tokens=f[0][1],
                    G2_output_tokens=g[0][1],
                    F_text_sha256=signature(f[0]),
                    G2_text_sha256=signature(g[0]),
                    common_prefix_characters=prefix,
                    native_distinct_text_length_pairs=len(set(a)),
                    native_rounds_equal_F=same_f,
                    native_rounds_equal_G2=same_g,
                    seen_on_native=pattern,
                )
            )
        stable_triples.append(
            dict(
                workload=key,
                positions=len(runs_per_arm["A"]),
                individually_repeatable_all_arms=sum(groups.values()),
                **{
                    g: groups[g]
                    for g in ("all_equal", "A_F", "A_G2", "F_G2", "all_distinct")
                },
            )
        )
        assert stable == int(official[key]["stable_within_both"])
        assert different == int(official[key]["stable_but_distinct"])
    totals = {k: sum(r[k] for r in stable_triples) for k in list(stable_triples[0])[1:]}
    assert totals["positions"] == 1048
    print("Three-arm repeated output agreement", totals)
    with output.with_name("three-arm-repeatability.csv").open("w", newline="") as file:
        w = csv.DictWriter(
            file, fieldnames=list(stable_triples[0]), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(stable_triples)
    assert len(rows) == sum(int(r["stable_but_distinct"]) for r in official.values())
    with output.open("w", newline="") as file:
        w = csv.DictWriter(
            file,
            fieldnames=[
                "workload",
                "request_index_zero_based",
                "input_tokens",
                "F_output_tokens",
                "G2_output_tokens",
                "F_text_sha256",
                "G2_text_sha256",
                "common_prefix_characters",
                "native_distinct_text_length_pairs",
                "native_rounds_equal_F",
                "native_rounds_equal_G2",
                "seen_on_native",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    print("Stable F/G2 disagreements", len(rows), "observed on native", dict(counts))
    print(
        "First character differs", sum(r["common_prefix_characters"] == 0 for r in rows)
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use ordinary Python with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    summarize(args.runs, args.out)
