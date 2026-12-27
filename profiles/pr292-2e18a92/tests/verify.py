"""Verify PR-specific statements from the exported data. No GPU or third-party library required."""

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
h = root / "h100"
r = h / "readback/reports"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_bytes())


def verify_matrix():
    matrix = read(h / "matrix.json")
    launches = read(h / "launches.json")
    keys = {}
    for name in ["work", "extras"]:
        keys.update(read(root / f"tests/kit/{name}.json"))
    for k, digest in matrix["workloads"].items():
        actual = json.dumps(keys[k], sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(actual.encode()).hexdigest() == digest
    for job in matrix["orders"]:
        if job["test"] != "formal":
            continue
        cmd = launches[job["name"]]
        argv = cmd["argv"]
        assert "--distributed-executor-backend" not in argv
        assert "--profiler-config" not in argv and cmd["env"]["VLLM_PLUGINS"] == "rlt"
        config = json.loads(argv[argv.index("--compilation-config") + 1])
        assert config["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        if job["grid"] == "miss":
            assert config["decode_cudagraph_capture_request_sizes"] == [1, 2, 4]
            assert config["prefill_cudagraph_capture_token_sizes"][:2] == [8, 16]
    for device, n, m in (("3080", 744, 6120), ("h100", 348, 5820)):
        f = root / "3080" if device == "3080" else r
        d = read(f / "http/verified.json")
        assert d["windows"] == n and d["requests"] == m and d["disagreements"] == 0
        assert d["finish_counts"] == {"length": m}
        print(device, n, "windows", m, "requests", d["tokens"], "output tokens")
    for grid, arms, n, m in [("main", "AC", 144, 2688), ("miss", "CJ", 60, 444)]:
        w = [
            x
            for x in rows(r / "full/windows.csv")
            if x["test"] == "formal" and x["grid"] == grid and x["arm"] in arms
        ]
        assert len(w) == n and sum(int(x["complete"]) for x in w) == m
        assert all(x["failed"] == "0" and x["requests"] == x["complete"] for x in w)
    assert len(list((root / "traces/out").glob("*/profile/*.pt.trace.json.gz"))) == 12


def verify_fallback():
    chart = rows(h / "full-miss.csv")
    for device, directory, prefix in (
        ("H100", r / "full", ("gap-{}1", "gap-{}2")),
        ("3080", root / "3080/missnew", ("L-missnew-{}", "R-missnew-{}")),
    ):
        win = rows(directory / "windows.csv")
        inv = [
            s
            for s in rows(directory / "sessions.csv")
            if s["test"] == "formal" and s["grid"] == "miss"
        ]
        assert {s["graphs"] for s in inv} == {"90"}
        assert all(s["drain"] == "True" for s in inv)
        for x in chart:
            if x["device"] != device:
                continue
            for arm in "CJ":
                tag = prefix[int(x["order"]) - 1].format(arm)
                v = [
                    float(t[x["metric"]]) for t in win if t["work"] == x["work"] and t["job"] == tag
                ]
                assert len(v) == 3 and math.isclose(median(v), float(x[arm]))
            assert math.isclose(float(x["J"]) / float(x["C"]), float(x["ratio"]))
        checks = r / "gap-summary" if device == "H100" else directory / "compare"
        assert [(v["paired"], v["different"]) for v in rows(checks / "output-check.csv")] == [
            ("222", "0")
        ]
    route = rows(r / "full/routes.csv")
    for arm in ("C", "J"):
        for work, target in (("d5", 8), ("d8", 8), ("d12", 16)):
            rr = [v for v in route if v["job"] == f"gap-check-{arm}" and v["work"] == work]
            assert sorted(v["rank"] for v in rr) == ["0", "1"]
            for v in rr:
                graphs = ast.literal_eval(v["graph"])
                assert int(v["fallback"]) == (235 if arm == "C" else 0)
                if arm == "J":
                    assert graphs[f"PIECEWISE-{target}"] == 235
                    assert int(v["decode-steps"]) == 141 and not ast.literal_eval(v["reused"])
    print("All six H100 route checks confirmed. Each GPU used the same PIECEWISE width.")


def verify_reuse():
    proof = rows(r / "verified/activations.csv")
    for arm, rpc, hits, prep in (("A", 1280, 0, 1280), ("C", 640, 381, 518)):
        rr = [x for x in proof if x["job"] == "c1-" + arm]
        assert sorted(x["rank"] for x in rr) == ["0", "1"]
        for x in rr:
            actual = tuple(int(x[k]) for k in ("schedules", "rpc", "reuse", "prep_calls"))
            assert actual == (640, rpc, hits, prep)
    cx = rows(h / "supplemental/reports/consistency.csv")
    for pair in ("AC", "CX"):
        fixed = [v for v in cx if v["pair"] == pair and v["mode"] != "free"]
        assert len(fixed) == 3 and sum(int(v["matched"]) for v in fixed) == 1152
        assert all(int(v["differences"]) == 0 for v in fixed)
    diag = rows(root / "experimental/width-513.csv")
    for arm in "ACX":
        core = [x for x in diag if x["arm"] == arm]
        assert len(core) == 36 and all(x["width"] == "520" for x in core)
        assert sum(int(x["hits"]) for x in core) == (34 if arm == "X" else 0)
    print("C1 RPC and Core counts, fixed queue controls, 513-token diagnostic verified.")


if __name__ == "__main__":
    verify_matrix()
    verify_fallback()
    verify_reuse()
