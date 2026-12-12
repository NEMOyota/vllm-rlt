"""Recompute the key PR counts and throughput changes from the public files."""

import csv
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def rows(name, **filters):
    with (ROOT / name).open(newline="") as src:
        return [r for r in csv.DictReader(src) if all(r[k] == v for k, v in filters.items())]


def total(records, col):
    return sum(int(r[col]) for r in records)


def mid(records, field):
    assert len(records) == 3
    return median(float(r[field]) for r in records)


def change(a, b):
    return 100 * (b / a - 1)


def operators():
    widths = [*range(1, 130), 255, 256, 257, 511, 512]
    expected = set(product([1, 3], [257, 258, 259], widths))
    audit = read("h100/operators/validation.json")
    assert sorted(x["rank"] for x in audit) == list(range(4))
    for v in audit:
        rank = v["rank"]
        o = read(f"h100/operators/operator-r{rank}.json")
        assert v["weights"] == o["weights"] and o["unchanged"] and o["rank"] == rank
        assert v["launch_checks"] == 1024 and v["real_keys"] == v["warm_keys"] == 18
        assert len(v["points"]) == 12
        assert len(o["points"]) == len(expected) == 804
        assert {tuple(p[:3]) for p in o["points"]} == expected
        assert all(len(p) == 10 and 0 <= p[3] < p[2] and not any(p[4:]) for p in o["points"])
        assert all(not any(x[2:]) for x in o["blends"])
        assert all(
            x["baseline"] == x["padded_delta"] == x["pinned_delta"] == 0 for x in o["replay"]
        )
        for arm, pre in [("W0", 12), ("W1", 18)]:
            keys = set()
            serving = 0
            us = 0
            for row in rows("h100/bmm-compile-events.csv", arm=arm, rank=str(rank)):
                t = int(row["end_relative_ns"])
                phase = (
                    "startup"
                    if t <= 0
                    else "serving"
                    if t <= int(row["serving_end_relative_ns"])
                    else "diagnostics"
                )
                assert phase == row["phase"]
                if phase == "diagnostics" or row["hit"] == "True":
                    continue
                keys.add(row["key"])
                if phase == "serving":
                    serving += 1
                    us += int(row["elapsed_us"])
            assert len(keys) == 18 and serving == 18 - pre
            (summary,) = rows("h100/jit.csv", arm=arm, rank=str(rank))
            assert int(summary["before_ready"]) == pre and int(summary["online_misses"]) == serving
            assert isclose(float(summary["online_total_ms"]), us / 1000)
    print("H100 TP4    3,216 operator checks, 18/18 keys, 6 -> 0 serving misses per rank")


def services():
    data = rows("h100/serving-windows.csv")
    assert len(data) == len({r["id"] for r in data}) == 192
    assert [total(data, c) for c in ["requests", "failures", "output_tokens", "itl_requests"]] == [
        12672,
        0,
        406256,
        12546,
    ]
    pairs = rows("h100/pairs.csv")
    assert len(pairs) == 40
    for p in pairs:
        for side in ["a", "b"]:
            launch = [x for x in data if x["service"] == p[side] and x["load"] == p["load"]]
            for metric in ["tok_s", "e2e95_ms", "ttft95_ms", "itl99_ms"]:
                assert isclose(mid(launch, metric), float(p[metric + "_" + side]))
        assert isclose(
            change(float(p["tok_s_a"]), float(p["tok_s_b"])), float(p["tok_s_pct"]), abs_tol=1e-8
        )
    joint = [p for p in pairs if p["contrast"] == "joint_vs_upstream"]
    assert len(joint) == 16 and all(
        float(p["tok_s_pct"]) > 0 and float(p["e2e95_ms_delta"]) < 0 for p in joint
    )
    for summary in rows("h100/comparison.csv"):
        pair = [p for p in pairs if all(p[k] == summary[k] for k in ("contrast", "load", "block"))]
        assert len(pair) == 2
        pct = median(float(p["tok_s_pct"]) for p in pair)
        assert isclose(pct, float(summary["tok_s_pct"]), abs_tol=1e-8)
        if summary["load"] == "Dynamic-C128" and summary["contrast"] == "BMM":
            print(
                "Dynamic C128",
                summary["block"],
                [round(float(p["tok_s_pct"]), 1) for p in pair],
                f"median {pct:+.1f}%",
            )
    assert len(rows("h100/snapshot-checks.csv", all_captured_bytes_identical="True")) == 8
    assert (
        len(rows("h100/snapshot-coverage.csv", control_t6_t8_match="True", t6_t8_deltas="0")) == 16
    )
    print("H100 TP4    192 formal windows, 40 paired contrasts, 16/16 joint gains")


def retest():
    data = rows("c128/c128-windows.csv")
    assert (
        len(data) == 60
        and total(data, "requests") == 7680
        and total(data, "output_tokens") == 152700
        and not total(data, "failures")
    )
    scores = {}
    for s in rows("c128/medians.csv"):
        arm, service = s["name"].split("-", 1)
        launch = [
            x
            for x in data
            if x["service"] == service and x["arm"] == arm and x["phase"] == s["phase"]
        ]
        val = mid(launch, "tok_s")
        assert isclose(val, float(s["median_tps"]))
        scores[s["name"], s["phase"]] = val
    assert len(scores) == 20
    for p in rows("c128/paired.csv"):
        pct = change(*(scores[p[side], p["phase"]] for side in ["reference", "candidate"]))
        assert isclose(pct, float(p["tps_pct"]), abs_tol=1e-8)
        if p["factor"] == "BI BMM":
            print("Retest", p["phase"], p["reference"], p["candidate"], f"{pct:+.1f}%")
    incident = read("c128/incident.json")
    assert all(x["kernel_paths"] == incident["path"] for x in rows("c128/historical-gaps.csv"))


def ampere():
    formal = rows("rtx3080/trials.csv", kind="formal")
    runs = {(r["arm"], r["rep"]) for r in formal}
    seq = [r for r in rows("rtx3080/greedy.csv") if (r["arm"], r["rep"]) in runs]
    assert len(runs) == 6 and total(seq, "greedy") == total(seq, "n") == 144
    rates = []
    for arm, n in [("A", 2), ("B", 0)]:
        a = rows("rtx3080/windows.csv", arm=arm, kind="formal", wave="first")
        assert total(a, "samples") == 1032
        events = rows("rtx3080/compiler.csv", arm=arm, phase="first", kernel="bmm_kernel")
        assert [int(r["misses"]) for r in events] == [n, n]
        rate = mid(rows("rtx3080/conditioned-windows.csv", arm=arm, phase="measured"), "tps")
        rates.append(rate)
        print(
            f"RTX 3080 {arm}  P95 {mid(a, 'itl95'):.1f} ms, P99 {mid(a, 'itl99'):.1f} ms, "
            f">500 ms {total(a, 'over500')}/1032, conditioned {rate:.1f} tok/s"
        )
    print(f"Conditioned {change(*rates):+.1f}%")
    for tp, n in [(2, 15), (4, 22)]:
        q = read(f"rtx3080/qualification-{tp}.json")
        assert len(q["checks"]) == n and all(q["checks"].values()) and not q["failed"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation")
    operators()
    services()
    retest()
    ampere()
