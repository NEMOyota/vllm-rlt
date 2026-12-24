"""Client-visible E2E decomposition on matched deliveries, in milliseconds.

For each side, E2E = TTFT + gap12 + (output length - 2) * rest_tpot.
Separate length effects by averaging the two exact orders of substitution.
No time from a merged boundary is interpolated. NIXL's aggregate counters
are not synchronized per-request timestamps and never enter this identity.
"""

import argparse
import csv
import math
import statistics as st
from collections import defaultdict, Counter
from pathlib import Path
from reduce import PRIMARY, table


def elapsed_split(ref, test):
    def timing(r):
        n = int(r["tokens"]) - 2
        assert n > 0
        a, b, c, e = (float(r[k]) for k in ("ttft", "gap1", "rest_tpot", "e2e"))
        assert math.isclose(e, a + b + n * c, abs_tol=1e-6, rel_tol=1e-11)
        return n, a, b, c, e

    u, s0, g0, d0, t0 = timing(ref)
    v, s1, g1, d1, t1 = timing(test)
    speed = (v + u) * 0.5 * (d1 - d0)
    length = (v - u) * 0.5 * (d1 + d0)
    assert math.isclose(t1 - t0, s1 - s0 + g1 - g0 + length + speed, abs_tol=1e-6)
    return dict(
        ref_ttft=s0,
        arm_ttft=s1,
        ref_gap=g0,
        arm_gap=g1,
        ref_rest_per_token=d0,
        arm_rest_per_token=d1,
        ref_length=u + 2,
        arm_length=v + 2,
        ref_e2e=t0,
        arm_e2e=t1,
        delta_ttft=s1 - s0,
        delta_gap=g1 - g0,
        delta_later_time=speed,
        delta_output_length_time=length,
        delta_e2e=t1 - t0,
    )


def compare(root):
    by = {}
    work = []
    with (root / "requests.csv").open() as f:
        for r in csv.DictReader(f):
            case = r["case"]
            if not case.startswith("W"):
                continue
            if case not in work:
                work.append(case)
            key = (r["arm"], case, int(r["round"]), int(r["index"]))
            assert key not in by
            by[key] = r
    # Check same W input SHA and request ordinal from the stable protocol.
    plans = {}
    with (root / "windows.csv").open() as f:
        for r in csv.DictReader(f):
            if not r["case"].startswith("W"):
                continue
            k = (r["case"], int(r["round"]))
            assert plans.setdefault(k, (r["plan_sha256"], int(r["offered"]))) == (
                r["plan_sha256"],
                int(r["offered"]),
            )
    out = []
    valid = []
    for a, b in PRIMARY:
        for case in work:
            for j in (1, 2, 3):
                if (a, case, j, 0) not in by or (b, case, j, 0) not in by:
                    continue
                n = plans[case, j][1]
                sections = defaultdict(list)
                reasons = Counter()
                for i in range(n):
                    x = by[a, case, j, i]
                    y = by[b, case, j, i]
                    assert x["prompt_len"] == y["prompt_len"] and x["cap"] == y["cap"]
                    if x["status"] != "PASS" or y["status"] != "PASS":
                        reasons["fail"] += 1
                        continue
                    if min(int(x["tokens"]), int(y["tokens"])) < 3:
                        reasons["too_short"] += 1
                        continue
                    if not all(q["gap1"] and q["rest_tpot"] for q in (x, y)):
                        reasons["no_gap"] += 1
                        continue
                    e = elapsed_split(x, y)
                    sections["observed"].append(e)
                    if x["out_sha256"] == y["out_sha256"]:
                        sections["same_tokens"].append(e)
                n_good = len(sections["observed"])
                assert n_good + sum(reasons.values()) == n
                valid.append(
                    dict(
                        reference=a,
                        arm=b,
                        case=case,
                        round=j,
                        offered=n,
                        matched=n_good,
                        excluded_failed=reasons["fail"],
                        excluded_len_1_2=reasons["too_short"],
                        excluded_first_gap=reasons["no_gap"],
                        identical_output=len(sections["same_tokens"]),
                    )
                )
                for group, xs in sections.items():
                    if not xs:
                        continue
                    row = dict(
                        reference=a,
                        arm=b,
                        case=case,
                        round=j,
                        subset=group,
                        complete_window_pair=not reasons["fail"],
                        pairs=len(xs),
                    )
                    row.update({k: st.fmean(z[k] for z in xs) for k in xs[0]})
                    assert (
                        abs(
                            row["delta_e2e"]
                            - sum(
                                row[k]
                                for k in (
                                    "delta_ttft",
                                    "delta_gap",
                                    "delta_later_time",
                                    "delta_output_length_time",
                                )
                            )
                        )
                        < 1e-5
                    )
                    out.append(row)
    table(root / "duration-components.csv", out)
    table(root / "duration-coverage.csv", valid)
    print(
        "Paired mean durations:",
        len(valid),
        "case-round pairs,",
        sum(x["matched"] for x in valid),
        "request comparisons",
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    a = p.parse_args()
    compare(a.summary)
