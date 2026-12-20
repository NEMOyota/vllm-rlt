"""Build study 03 tables from checked windows. Never pool restart orders."""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

W = [
    "W1-c1-n8",
    "W1-c1-n64",
    "W2-c32-n64",
    "W3-c1-n8",
    "W3-c1-n64",
    "W3-c4-n8",
    "W3-c16-n32",
    "W4-c32-n64",
    "W5-c8-n32",
    "W5-c8-n64",
    "W6-c8-n64",
    "W6-c8-n256",
    "W7-c32-n64",
    "W7-c32-n256",
]
C8 = ["CB8", "V8", "Mixed-C8"]
FAIR = ["one-long", "arrivals", "pressure", "refill-long", "refill-short", "active"]
REV = ["pressure", "active"]
SCHED = ["F", "G1", "G2", "G3"]
WA = ["A", "F", "G2"]
PRIMARY = ["output_tps", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms", "tpot_p95_ms"]
EXTRA = [
    "completed_rps",
    "ttft_p99_ms",
    "tpot_p99_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
]
BASE = PRIMARY + EXTRA
EARLY = [
    a + "_" + b
    for a in ["short", "long"]
    for b in (
        "ttft_p50_ms",
        "ttft_p95_ms",
        "tpot_p95_ms",
        "itl_p95_ms",
        "itl_p99_ms",
        "e2e_p50_ms",
        "e2e_p95_ms",
        "firstgap50",
        "firstgap95",
        "firstgap99",
        "t850",
        "t895",
        "t899",
        "early50",
        "early95",
        "early99",
    )
]
SPEED = ("output_tps", "completed_rps")
SCOPE = [
    ("main", W, WA),
    ("main", C8, SCHED),
    ("main", FAIR, SCHED),
    ("tight", FAIR, SCHED),
    ("reverse", REV, SCHED),
]
ROOT = Path(__file__).resolve().parents[2] / "data/pr4"


def load(p):
    with Path(p).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def emit(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def num(x):
    if x in ("", None):
        return None
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"Not a finite value {x}")
    return v


def med(rows, key):
    v = [num(r.get(key)) for r in rows]
    return st.median(v) if None not in v and len(v) == 3 else None


def perf(base, candidate, key):
    if base is None or candidate is None or min(base, candidate) <= 0:
        return None
    return candidate / base if key in SPEED else base / candidate


def rel(base, candidate):
    return None if not base or candidate is None else (candidate / base - 1) * 100


def valid_window(r):
    return not (int(r["failed"]) or int(r.get("invalid_lengths") or 0))


def totals(window, k):
    return sum(int(x.get(k) or 0) for x in window)


def qualify(raw):
    groups = defaultdict(list)
    inputs = defaultdict(set)
    for row in raw:
        key = (row["phase"], row["workload"], row["arm"])
        groups[key].append(row)
        inputs[(row["phase"], row["workload"], row["rep"])].add(row["input_sha"])
        assert math.isclose(
            float(row["output_tps"]), int(row["output_tokens"]) / float(row["wall_s"]), rel_tol=1e-6
        )
    assert all(len(z) == 1 for z in inputs.values()) and len(inputs) == 93
    assert set(groups) == {(p, t, a) for p, ts, arms in SCOPE for t in ts for a in arms}
    assert len(raw) == 330
    assert sum(int(x["requests"]) for x in raw if x["workload"] in W) == 9432
    assert sum(int(x["requests"]) for x in raw if x["workload"] not in W) == 2724
    summary = {}
    for p, ts, arms in SCOPE:
        for t in ts:
            for a in arms:
                rr = sorted(groups[p, t, a], key=lambda x: int(x["rep"]))
                assert [int(x["rep"]) for x in rr] == [0, 1, 2]
                n = totals(rr, "requests")
                if t in W:
                    assert n == 3 * int(t.split("-n")[-1])
                s = dict(
                    phase=p,
                    blocks=3072 if p == "main" else 1536,
                    workload=t,
                    arm=a,
                    requests=n,
                    failed=totals(rr, "failed"),
                    invalid_lengths=totals(rr, "invalid_lengths"),
                    tokens=totals(rr, "output_tokens"),
                    itl_intervals=totals(rr, "itl_intervals"),
                    count_mismatch=totals(rr, "itl_count_mismatch") if t in W else None,
                    merged_excluded=totals(rr, "merged_requests") if t not in W else None,
                    usable_early_short=totals(rr, "short_eligible") if t not in W else None,
                    usable_early_long=totals(rr, "long_eligible") if t not in W else None,
                    ok=all(valid_window(r) for r in rr),
                )
                for k in BASE + ([] if t in W else EARLY + ["offset_lag_p95_ms"]):
                    s[k] = med(rr, k)
                    if k in PRIMARY:
                        vals = [num(r[k]) for r in rr]
                        s[k + "_lo"] = min(vals) if None not in vals else None
                        s[k + "_hi"] = max(vals) if None not in vals else None
                summary[p, t, a] = s
    return summary, groups


def effects(summary, groups):
    records = []
    checks = []
    for phase, tests, arms in SCOPE:
        for t in tests:
            contrasts = (
                [("A", "F"), ("A", "G2"), ("F", "G2")]
                if t in W
                else [("F", "G1"), ("G1", "G2"), ("G2", "G3"), ("F", "G2"), ("F", "G3")]
            )
            for a, b in contrasts:
                x = summary[phase, t, a]
                y = summary[phase, t, b]
                for k in BASE + ([] if t in W or t in C8 else EARLY):
                    ratio = perf(x[k], y[k], k)
                    if ratio is None and k not in PRIMARY:
                        continue
                    gate = t in W and a == "A" and k in PRIMARY
                    status = (
                        (
                            "BLOCKED"
                            if ratio is None or not x["ok"] or not y["ok"]
                            else "PASS"
                            if ratio >= 0.95
                            else "FAIL"
                        )
                        if gate
                        else "REFERENCE"
                    )
                    pairs = []
                    for i in range(3):
                        ref = next(s for s in groups[phase, t, a] if int(s["rep"]) == i)
                        cand = next(s for s in groups[phase, t, b] if int(s["rep"]) == i)
                        pairs.append(perf(num(ref.get(k)), num(cand.get(k)), k))
                    record = dict(
                        phase=phase,
                        workload=t,
                        reference=a,
                        arm=b,
                        metric=k,
                        baseline=x[k],
                        candidate=y[k],
                        change_pct=rel(x[k], y[k]),
                        higher_is_better=(k in SPEED),
                        attainment=ratio,
                        verdict=status,
                        round1=pairs[0],
                        round2=pairs[1],
                        round3=pairs[2],
                        paired_wins=sum(r > 1 for r in pairs if r is not None),
                        paired_valid=sum(r is not None for r in pairs),
                    )
                    records.append(record)
                    if gate:
                        checks.append(record)
    assert len(checks) == 140
    return records, checks


def output_pairs(folder):
    data = load(folder / "pairs.csv")
    diffs = load(folder / "differences.csv")

    def check(r):
        return tuple(r[k] for k in ["phase", "workload", "rep", "ref", "arm"])

    nz = Counter(check(x) for x in diffs)
    assert len(data) == 14 * 3 * 3 + 17 * 3 * 5 and len({check(r) for r in data}) == len(data)
    assert all(int(x["different"]) == nz[check(x)] for x in data)
    assert sum(int(x["different"]) for x in data) == len(diffs)
    count = defaultdict(lambda: [0, 0, 0, 0])
    for row in data:
        phase, t, rep, a, b = check(row)
        case = t.split("-")[0] if t in W else ("custom C8" if t in C8 else "fairness")
        label = (case, a, b, row["comparison"])
        count[label][0] += int(row["n"])
        count[label][1] += int(row["different"])
    for row in diffs:
        phase, t, rep, a, b = check(row)
        case = t.split("-")[0] if t in W else ("custom C8" if t in C8 else "fairness")
        label = (case, a, b, "text+length" if t in W else "token IDs")
        count[label][2] += int(row["len"] != row["ref_len"])
        count[label][3] += int(row["first_token"] == "0")
    return [
        dict(
            test=t,
            reference=a,
            arm=b,
            comparison=kind,
            requests=n,
            identical=n - d,
            different=d,
            unequal_lengths=e,
            first_token_changed=f if kind == "token IDs" else None,
        )
        for (t, a, b, kind), (n, d, e, f) in sorted(count.items())
    ]


def efficiency(folder):
    rows = load(folder / "observations.csv")
    wait = load(folder / "wait-requests.csv")
    idx = defaultdict(list)
    for r in wait:
        idx[r["phase"], r["arm"], r["workload"]].append(r)
    assert len(rows) == len(idx) == 48
    assert {(r["phase"], r["arm"], r["workload"]) for r in rows} == {
        (p, a, w) for a in SCHED for w in FAIR for p in ("audit", "audit-tight")
    }
    for r in rows:
        reqs = idx[r["phase"], r["arm"], r["workload"]]
        assert int(r["requests"]) == len(reqs) == int(r["released"])
        assert int(r["prelude"]) + int(r["core"]) + int(r["coda"]) == int(r["dispatches"])
        for q in reqs:
            assert q["released"] == "True"
            assert int(q["wait_dispatches"]) == sum(
                int(q[k]) for k in ("kv", "slots", "window", "throttle", "eligible", "other")
            )
        for cohort in ("short", "long"):
            sub = [q for q in reqs if q["cohort"] == cohort]
            assert sub
            for k in ("kv", "slots", "window", "throttle", "eligible", "other", "wait_dispatches"):
                r[cohort + "_" + k + "_sum"] = totals(sub, k)
    return rows


def report(folder):
    raw = load(folder / "windows.csv")
    summary, groups = qualify(raw)
    comparisons, checks = effects(summary, groups)
    diffs = output_pairs(folder)
    diag = efficiency(folder)
    result = {}
    for a in ("F", "G2"):
        gates = [g for g in checks if g["arm"] == a]
        verdicts = {t: [g for g in gates if g["workload"] == t] for t in W}
        result[a] = dict(
            measurements=dict(Counter(g["verdict"] for g in gates)),
            complete_cases=sum(all(g["verdict"] == "PASS" for g in v) for v in verdicts.values()),
            failed_cases=[t for t, v in verdicts.items() if any(g["verdict"] != "PASS" for g in v)],
            passed_by_metric={
                k: sum(g["metric"] == k and g["verdict"] == "PASS" for g in gates) for k in PRIMARY
            },
        )
    emit(folder / "medians.csv", list(summary.values()))
    emit(folder / "contrasts.csv", comparisons)
    emit(folder / "rfc236.csv", checks)
    emit(folder / "below-95.csv", [r for r in checks if r["verdict"] != "PASS"])
    emit(folder / "output-summary.csv", diffs)
    emit(folder / "efficiency.csv", diag)
    (folder / "gates.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
