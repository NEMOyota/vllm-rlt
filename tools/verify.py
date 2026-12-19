"""Independently cross-check the published results using only Python's standard library."""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tp = root / "data" / "tp2"


def read(file, path=tp):
    with (path / (file + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-8), (x, y)


def check():
    plan = json.loads((tp / "plan.json").read_text())
    inputs = defaultdict(list)
    for r in read("requests"):
        inputs[r["workload"], r["rep"]].append(r)
    arms = {}
    expected = set()
    for service in plan["services"]:
        c = service["config"]
        arms[c["phase"], c["arm"]] = c
        for name in c["names"]:
            for rep in range(3):
                expected.add((c["phase"], c["arm"], name, str(rep)))
    windows = read("windows")
    assert len(arms) == 18 and plan["formal"] == len(windows) == 489
    assert Counter(r["phase"] for r in windows) == dict(main=312, reverse=132, tight=45)
    for field, total in (
        ("requests", 11940),
        ("failed", 0),
        ("output_tokens", 293028),
        ("merged_requests", 4),
    ):
        assert sum(int(r[field]) for r in windows) == total
    groups = defaultdict(list)
    for r in windows:
        p, a, w, n = (r[k] for k in ("phase", "arm", "workload", "rep"))
        expected.remove((p, a, w, n))
        cases = inputs[w, n]
        assert r["revision"] == arms[p, a]["revision"]
        assert len(cases) == int(r["requests"])
        assert {t["input_sha"] for t in cases} == {r["input_sha"]}
        assert sum(int(t["output_tokens"]) for t in cases) == int(r["output_tokens"])
        assert int(r["merged_requests"]) + int(r["itl_requests"]) == len(cases)
        close(r["output_tps"], int(r["output_tokens"]) / float(r["wall_s"]))
        groups[p, a, w].append(r)
    assert not expected
    cells = {(r["phase"], r["arm"], r["workload"]): r for r in read("cells")}
    assert len(cells) == 163 and groups.keys() == cells.keys()
    for key, rs in groups.items():
        assert len(rs) == 3
        for m in (
            "output_tps",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "tpot_p95_ms",
            "itl_p95_ms",
        ):
            if all(r[m] for r in rs):
                close(cells[key][m], statistics.median(float(r[m]) for r in rs))
    count = 0
    for kind in ("independent", "incremental", "cumulative", "vs-native", "pr4"):
        for r in read(kind):
            p, w, a, b, m = (
                r[k] for k in ("phase", "workload", "arm", "ref", "metric")
            )
            x, y = [
                statistics.median(float(s[m]) for s in groups[p, k, w]) for k in (a, b)
            ]
            close(x, r["arm_median"])
            close(y, r["ref_median"])
            percent = 100 * (x / y - 1)
            close(percent, r["raw_delta_pct"])
            close(percent if m == "output_tps" else -percent, r["improvement_pct"])
            ratio = 100 * (x / y if m == "output_tps" else y / x)
            close(ratio, r["attainment_pct"])
            count += 1
    for r in read("reverse-check"):
        for p in ("main", "reverse"):
            k = (p, r["workload"], r["arm"], r["ref"], r["metric"])
            x, y = [float(cells[p, a, k[1]][k[4]]) for a in k[2:4]]
            close(100 * (x / y if k[4] == "output_tps" else y / x), r[p + "_pct"])
    print(
        f"Verified {len(windows)} windows, {len(cells)} medians and {count} comparisons."
    )
    pairs = defaultdict(Counter)
    for r in read("sequences"):
        key = (r["phase"], r["ref"], r["arm"], r["workload"])
        pairs[key].update(n=int(r["num"]), diff=int(r["divergent"]))
    n = diff = 0
    for r in read("token-audit"):
        item = pairs.pop((r["phase"], r["ref"], r["arm"], r["workload"]))
        assert item["n"] == int(r["requests"]) and item["diff"] == int(r["different"])
        if r["ref"] == "A":
            n += item["n"]
            diff += item["diff"]
    assert not pairs and (n, diff) == (9996, 410)
    print(
        f"Verified {diff}/{n} cross-arm sequence differences against same-phase native."
    )
    for folder, total, reqs, tokens in [
        ("padding", 36, 2400, 50052),
        ("rtx3080", 150, 570, 11340),
    ]:
        path = root / "data" / folder
        runs = [
            r
            for r in read("windows", path)
            if int(r["round"]) >= 0 and r.get("tp", "4") == "4"
        ]
        assert len(runs) == total
        assert sum(int(r["failed"]) for r in runs) == 0
        assert sum(int(r["requests"]) for r in runs) == reqs
        assert sum(int(r["output_tokens"]) for r in runs) == tokens
        tests = json.loads((path / "correctness.json").read_text())
        assert all(r["result"] == "PASS" for r in tests)
        print(
            f"Verified {folder} controls ({total} windows) and {len(tests)} recorded checks."
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    check()
