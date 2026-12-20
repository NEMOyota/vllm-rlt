"""Compare W outputs across repetitions and arms without storing prompt content."""

from __future__ import annotations

from itertools import combinations
import argparse
import hashlib
import json
from pathlib import Path

from aggregate import ROOT, W, WA, emit, load


def outputs(path):
    bench = json.loads((path / "bench.json").read_bytes())
    mark = json.loads((path / "evidence.json").read_bytes())
    sample = json.loads((path / "sample.json").read_bytes())
    assert (
        mark["file_sha"]
        == hashlib.sha256((path / "bench.json").read_bytes()).hexdigest()
    )
    assert bench["failed"] == mark["failed"] == 0 and not mark["invalid"]
    assert all(
        len(bench[k]) == bench["completed"]
        for k in ("generated_texts", "output_lens", "input_lens")
    )
    sig = (mark["input_sha"], sample["text_sha"], tuple(bench["input_lens"]))
    return sig, list(zip(bench["generated_texts"], bench["output_lens"], strict=True))


def analysis(runs, dst):
    stats = []
    comparisons = []
    pairs = {
        (r["workload"], int(r["rep"]), r["ref"], r["arm"]): int(r["different"])
        for r in load(dst / "pairs.csv")
        if r["workload"] in W
    }
    windows = {
        (r["workload"], int(r["rep"]), r["arm"]): r
        for r in load(dst / "windows.csv")
        if r["workload"] in W
    }
    assert len(pairs) == len(windows) == 126
    for key in W:
        matched = set()
        by_arm = {}
        for arm in WA:
            spans = []
            for rep in range(3):
                sig, observed = outputs(
                    runs / ("main-" + arm) / (key + "-r" + str(rep + 1))
                )
                matched.add(sig)
                assert len(matched) == 1
                row = windows[key, rep, arm]
                assert sig[0] == row["input_sha"]
                assert sum(y for _, y in observed) == int(row["output_tokens"])
                assert (
                    len(observed) == int(row["requests"]) == int(key.rsplit("n", 1)[1])
                )
                spans.append(observed)
            by_slot = list(zip(*spans, strict=True))
            by_arm[arm] = by_slot
            n = len(by_slot)
            counts = [
                sum(x != y for x, y in zip(a, b, strict=True))
                for a, b in combinations(spans, 2)
            ]
            stats.append(
                dict(
                    workload=key,
                    arm=arm,
                    positions=n,
                    identical_all_three=sum(len(set(x)) == 1 for x in by_slot),
                    text_varies=sum(len({text for text, _ in x}) > 1 for x in by_slot),
                    length_varies=sum(
                        len({size for _, size in x}) > 1 for x in by_slot
                    ),
                    different_r1_r2=counts[0],
                    different_r1_r3=counts[1],
                    different_r2_r3=counts[2],
                    output_tokens=sum(sum(y for _, y in x) for x in by_slot),
                    ended_below_cap=sum(y < 512 for x in by_slot for _, y in x)
                    if key.startswith(("W6", "W7"))
                    else None,
                )
            )
        for a, b in combinations(WA, 2):
            p = list(zip(by_arm[a], by_arm[b], strict=True))
            contrasts = [[x != y for x, y in zip(f, g, strict=True)] for f, g in p]
            for r in range(3):
                assert sum(c[r] for c in contrasts) == pairs[key, r, a, b]
            stable = [(f, g) for f, g in p if len(set(f)) == len(set(g)) == 1]
            comparisons.append(
                dict(
                    workload=key,
                    reference=a,
                    arm=b,
                    positions=len(p),
                    identical_six=sum(len(set(f + g)) == 1 for f, g in p),
                    stable_within_both=len(stable),
                    stable_but_distinct=sum(f[0] != g[0] for f, g in stable),
                    disjoint_observed_outputs=sum(set(f).isdisjoint(g) for f, g in p),
                    different_any_round=sum(any(flags) for flags in contrasts),
                    different_every_round=sum(all(flags) for flags in contrasts),
                    different_total=sum(sum(flags) for flags in contrasts),
                    text_different_total=sum(
                        f[i][0] != g[i][0] for f, g in p for i in range(3)
                    ),
                    length_different_total=sum(
                        f[i][1] != g[i][1] for f, g in p for i in range(3)
                    ),
                )
            )
    assert len(stats) == len(comparisons) == 42
    emit(dst / "repeatability.csv", stats)
    emit(dst / "paired-stability.csv", comparisons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("destination", nargs="?", type=Path, default=ROOT)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    analysis(args.runs, args.destination)
    print("Checked all 126 W windows and output agreement within each service.")
