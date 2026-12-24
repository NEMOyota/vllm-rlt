"""Tabulate all misses, order sensitivity, transport and deployment costs without pooling windows."""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict, Counter
from pathlib import Path
from reduce import RATIOS, PRIMARY, table, dump, q, ratio


def records(p):
    if p.is_file():
        with p.open() as f:
            yield from csv.DictReader(f)


def num(row, k):
    return float(row[k]) if row.get(k) not in (None, "") else None


def pct(x, y):
    return (x - y) / y * 100 if x is not None and y else None


def summarize(dst):
    windows = list(records(dst / "windows.csv"))
    reqs = list(records(dst / "requests.csv"))
    c = {(r["arm"], r["case"]): r for r in records(dst / "cells.csv")}
    w = {(r["arm"], r["case"], int(r["round"])): r for r in windows}
    w_cases = list(dict.fromkeys(t for a, t in c if t.startswith("W")))
    scores = []
    counts = {}
    deployment = []
    cold = []
    for ref, target in PRIMARY:
        pairs = []
        for k in w_cases:
            if (ref, k) not in c or (target, k) not in c:
                continue
            b = c[ref, k]
            s = c[target, k]
            for m in RATIOS:
                avail = [
                    j for j in (1, 2, 3) if (ref, k, j) in w and (target, k, j) in w
                ]
                raw = [
                    ratio(num(w[ref, k, j], m), num(w[target, k, j], m), m)
                    if not (
                        int(w[ref, k, j]["failed"]) or int(w[target, k, j]["failed"])
                    )
                    else None
                    for j in avail
                ]
                if not raw:
                    continue
                x = num(b, m)
                y = num(s, m)
                r = ratio(x, y, m)
                is_valid = (
                    b["valid"] == "True"
                    and s["valid"] == "True"
                    and all(e is not None for e in raw)
                )
                cents = [t for t in raw if t is not None]
                threshold = (x * 0.95 if m == "tps" else x / 0.95) if x else None
                r0 = dict(
                    reference=ref,
                    arm=target,
                    case=k,
                    metric=m,
                    ref_value=x,
                    test_value=y,
                    delta=y - x if x and y else None,
                    delta_pct=pct(y, x),
                    normalized_pct=r,
                    value_needed_for_95=threshold,
                    relative_change_needed_pct=pct(threshold, y)
                    if is_valid and r < 95
                    else None,
                    round_1_pct=raw[0] if len(raw) else None,
                    round_2_pct=raw[1] if len(raw) > 1 else None,
                    round_3_pct=raw[2] if len(raw) > 2 else None,
                    below_in_rounds=sum(1 for z in cents if z < 95.0),
                    status=("PASS" if r >= 95 else "FAIL")
                    if is_valid
                    else "INCOMPLETE",
                )
                scores.append(r0)
                if is_valid:
                    pairs.append(r0)
        if pairs:
            counts[target + "/" + ref] = dict(
                metrics=len(pairs),
                pass_count=sum(x["status"] == "PASS" for x in pairs),
                below_all_three=sum(x["below_in_rounds"] == 3 for x in pairs),
                passed_but_any_round_below=sum(
                    x["status"] == "PASS" and x["below_in_rounds"] > 0 for x in pairs
                ),
                failed_but_any_round_reached=sum(
                    x["status"] == "FAIL" and x["below_in_rounds"] < 3 for x in pairs
                ),
                failed_individual=sum(x["below_in_rounds"] for x in pairs),
            )
    for g in ["G", "F"]:
        for k in w_cases:
            if not all((a, k) in c for a in ("H", g)):
                continue
            base = c["H", k]
            gcell = c[g, k]
            row = dict(
                split=g,
                case=k,
                complete=base["valid"] == "True" and gcell["valid"] == "True",
            )
            for f in (
                "tps",
                "requests_s",
                "ttft_p95",
                "tpot_p95",
                "e2e_p95",
                "gap1_p95",
                "rest_tpot_p50",
                "itl_p95",
            ):
                m = num(base, f)
                n = num(gcell, f)
                row.update(
                    {
                        f + "_colocated": m,
                        f + "_split": n,
                        f + "_normalized_pct": ratio(m, n, f),
                        f + "_change_pct": pct(n, m),
                    }
                )
            if row["complete"]:
                row["higher_throughput"] = row["tps_normalized_pct"] > 100
                row["lower_e2e_p95"] = row["e2e_p95_normalized_pct"] > 100
                row["both"] = row["higher_throughput"] and row["lower_e2e_p95"]
            deployment.append(row)
    # Counter fractions from the measured NIXL telemetry. Compare both time periods for each service.
    credits = []
    jitter = Counter()
    for x in records(dst / "jit.csv"):
        if x["scope"] == "formal":
            jitter[x["arm"], x["window"]] += 1
    for (a, k), r in c.items():
        x = [w[a, k, j] for j in range(1, 4) if (a, k, j) in w]
        reads = sum(num(v, "reads") or 0 for v in x)
        bytes_ = sum(num(v, "read_bytes") or 0 for v in x)
        dt = sum(num(v, "read_sum_ms") or 0 for v in x)
        ndesc = sum(num(v, "descriptors") or 0 for v in x)
        credits.append(
            dict(
                arm=a,
                case=k,
                windows=len(x),
                read_count=reads,
                total_bytes=bytes_,
                mean_read_mib=bytes_ / 2**20 / reads if reads else None,
                read_elapsed_mean_ms=dt / reads if reads else None,
                read_elapsed_window_median_ms=r["read_ms"],
                mean_descriptors=ndesc / reads if reads else None,
                window_median_gap_ms=r["gap1_p50"],
                window_gap_p95_ms=r["gap1_p95"],
                rest_tpot_p50_ms=r["rest_tpot_p50"],
                mean_util_p=r["util_pct0"],
                mean_util_d=r["util_pct1"],
                p_peak_mib=max(num(v, "peak_mib0") or 0 for v in x),
                d_peak_mib=max(num(v, "peak_mib1") or 0 for v in x),
            )
        )
        if k.startswith("W") and len(x) == 3:
            for metric in RATIOS:
                v = [num(item, metric) for item in x]
                if any(a1 is None for a1 in v):
                    continue
                cold.append(
                    dict(
                        arm=a,
                        case=k,
                        metric=metric,
                        first=v[0],
                        second=v[1],
                        third=v[2],
                        median=st.median(v),
                        max_min_ratio=max(v) / min(v) if min(v) else None,
                        first_relative_to_followups_pct=pct(v[0], st.mean(v[1:])),
                        jit_in_first=jitter[a, k + "-0"],
                        jit_in_second=jitter[a, k + "-1"],
                        jit_in_third=jitter[a, k + "-2"],
                    )
                )
    by = defaultdict(list)
    for r in reqs:
        by[r["arm"], r["key"]].append(r)
    request_facts = []
    for (a, name), v in by.items():
        ok = [r for r in v if r["status"] == "PASS"]
        info = dict(
            arm=a,
            key=name,
            attempts=len(v),
            successes=len(ok),
            completion_count=sum(float(r["tokens"]) for r in ok),
            early_stop=sum(int(r["tokens"]) < int(r["cap"]) for r in ok),
            merged=sum(r["itl_merged"] == "True" for r in ok),
        )
        if ok:
            for metric in ["ttft", "e2e"]:
                if name.startswith("paced"):
                    vals = sorted(float(i[metric]) + float(i["queue"]) for i in ok)
                    for p in (50, 95):
                        info[metric + "_including_queue_p" + str(p)] = q(vals, p)
            first = [num(row, "gap1") for row in ok if num(row, "gap1") is not None]
            info.update(
                first_intervals=len(first),
                first_over_100ms=sum(v > 100 for v in first),
                first_over_250ms=sum(v > 250 for v in first),
                first_over_500ms=sum(v > 500 for v in first),
            )
        request_facts.append(info)
    table(dst / "per-metric.csv", scores)
    table(
        dst / "below-95.csv",
        [
            r
            for r in scores
            if r["status"] == "FAIL" and (r["reference"], r["arm"]) in PRIMARY[:2]
        ],
    )
    table(dst / "equal-gpu.csv", deployment)
    table(dst / "cost-by-case.csv", credits)
    table(dst / "variability.csv", cold)
    table(dst / "exposure.csv", request_facts)
    deck = dict(thresholds=counts, equal_budget={})
    for g in ("F", "G"):
        d = [r for r in deployment if r["split"] == g and r["complete"]]
        if d:
            deck["equal_budget"][g] = {
                k: sum(s[k] for s in d)
                for k in ["higher_throughput", "lower_e2e_p95", "both"]
            }
    dump(dst / "sensitivity.json", deck)
    print(deck)
    return deck


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    summarize(p.parse_args().data)
