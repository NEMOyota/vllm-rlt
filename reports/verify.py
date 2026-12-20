"""Recompute the primary H100 TP2 tables from the published window measurements."""

import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RATE = "output_tps"
METRICS = (RATE, "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms", "tpot_p95_ms")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, *keys):
    values = {tuple(row[k] for k in keys): row for row in rows}
    if len(values) != len(rows):
        raise ValueError(f"Duplicate rows for {keys}")
    return values


def check(actual, expected, tolerance=1e-8):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{actual} differs from {expected}")


def rates(rows, workload, arm, field):
    return [float(rows[arm, workload, str(i)][field]) for i in range(3)]


def verify_windows(rows, arms, works, rounds):
    check(len(rows), len(arms) * len(works) * len(rounds))
    for work, rep in product(works, rounds):
        wave = [rows[arm, work, str(rep)] for arm in arms]
        fingerprints = {(row["input_sha"], row["requests"]) for row in wave}
        if len(fingerprints) != 1 or not wave[0]["input_sha"]:
            raise ValueError(f"Input mismatch on {work}, round {rep}")
        check(sum(int(row["failed"]) for row in wave), 0)


def verify_w():
    runs = index(read("reports/data/w-windows.csv"), "arm", "workload", "rep")
    checks = index(read("reports/data/w-checks.csv"), "arm", "workload", "metric")
    summaries = index(read("reports/data/w-medians.csv"), "case")
    works = [key[0] for key in summaries]
    check(len(works), 14)
    check(len(checks), 140)
    verify_windows(runs, ["A", "F", "G2"], works, range(3))
    misses = Counter()
    for arm in ("A", "F", "G2"):
        check(sum(int(row["requests"]) for row in runs.values() if row["arm"] == arm), 3144)
        for work, field in product(works, METRICS):
            vals = rates(runs, work, arm, field)
            check(median(vals), summaries[(work,)][f"{arm}_{field}"])
            if arm == "A":
                continue
            ref = rates(runs, work, "A", field)
            expected = checks[arm, work, field]
            check(median(ref), expected["baseline"])
            check(median(vals), expected["candidate"])
            numer, denom = (vals, ref) if field == RATE else (ref, vals)
            score = median(numer) / median(denom)
            check(score, expected["attainment"])
            if score < 0.95 or expected["verdict"] != "PASS":
                raise ValueError(f"Unexpected median verdict on {work}, {field}, {arm}")
            for i, (a, b) in enumerate(zip(numer, denom), 1):
                check(a / b, expected[f"round{i}"])
                if a / b < 0.95:
                    misses[arm, field] += 1
    if misses != {("F", "tpot_p95_ms"): 3, ("G2", "tpot_p95_ms"): 2}:
        raise ValueError(misses)
    print("W1–W7 verified. 126 windows, 140 median checks and 420 round scores.")


def verify_profiles():
    rows = index(read("profiles/tables/windows.csv"), "arm", "workload", "rep")
    stats = index(read("profiles/tables/medians.csv"), "arm", "work")
    works = ["W1", "W3", "Decode", "V8", "Mixed-C8", "Dynamic-C128"]
    arms = ["B", "C", "D0", "D", "E0", "E"]
    verify_windows(rows, arms, works, range(-1, 3))
    check(len(stats), 36)
    for arm, work in product(arms, works):
        for field in (*METRICS, "itl_p95_ms", "e2e_p95_ms"):
            check(median(rates(rows, work, arm, field)), stats[arm, work][field], 0.00011)
    check(sum(int(row["requests"]) for row in rows.values() if int(row["rep"]) >= 0), 3294)
    traces = index(read("profiles/tables/sources.csv"), "arm", "work", "mode", "rank")
    expected = set(product(arms, ("W1", "W3"), ("ops", "full"), ("0", "1")))
    if set(traces) != expected or len({row["sha256"] for row in traces.values()}) != 48:
        raise ValueError("Unexpected profile index")
    print("Individual PR tests verified. 108 windows, 36 warmups and 48 trace index rows.")


if __name__ == "__main__":
    verify_w()
    verify_profiles()
