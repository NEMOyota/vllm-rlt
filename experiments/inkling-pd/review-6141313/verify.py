"""Recompute the main claims from the archived data with the Python standard library."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
H = ROOT / "h100"
R = ROOT / "rtx3080"


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f]


def check_files():
    files = read_csv(ROOT / "files.csv")
    for entry in files:
        b = (ROOT / entry["file"]).read_bytes()
        assert hashlib.sha256(b).hexdigest() == entry["public_sha256"]
        if entry["representation"] in ("original", "original;gzip"):
            data = gzip.decompress(b) if entry["file"].endswith(".gz") else b
            assert hashlib.sha256(data).hexdigest() == entry["source_sha256"]
    print(f"Source inventory checked for {len(files)} published files.")


def check_3080():
    def sequences(label):
        windows = read_jsonl(R / label / "windows.jsonl.gz")
        assert len(windows) == 74
        result = {}
        for w in windows:
            assert w["p"]["finished"].keys() == {f"p{k[1:]}" for k in w["d"]["tokens"]}
            for req, tokens in w["d"]["tokens"].items():
                key = (w["plan"]["id"], req)
                assert key not in result
                result[key] = (w["p"]["finished"]["p" + req[1:]][-1], *tokens)
        return [w["manifest"] for w in windows], result

    base = sequences("fwd-base")
    trial = sequences("fwd-jit")
    assert base == trial and len(base[1]) == 833
    records = json.loads((R / "paired/logit-hashes.json").read_text())
    pairs = {}
    for r in records:
        k = (r["window"], r["role"], r["rank"])
        assert r["steps"] == len(r["data"])
        assert r["label"] not in pairs.setdefault(k, {})
        pairs[k][r["label"]] = r["data"]
    assert all(pair["fwd-base"] == pair["fwd-jit"] for pair in pairs.values())
    assert sum(len(pair["fwd-base"]) for pair in pairs.values()) == 300
    assert {(p, i) for _, p, i in pairs} == {("P", 0), ("P", 1), ("D", 0), ("D", 1)}
    print("RTX 3080 host fixture: 833 identical sequences and 300 identical sampled logits hashes.")


def check_h100():
    w = read_csv(H / "summary/windows.csv")
    assert len(w) == 63 and len({(r["arm"], r["key"]) for r in w}) == 63
    by_key = {(r["arm"], r["key"]): r for r in w}
    results = {}
    for arm in ("S", "F", "H"):
        raw = read_jsonl(H / f"raw/{arm}/formal.jsonl.gz")
        assert len(raw) == len({r["key"] for r in raw}) == 21
        seqs = {}
        for batch in raw:
            r = by_key[arm, batch["key"]]
            assert batch["phase"] == "formal" and batch["arm"] == arm and not batch["failed"]
            assert len(batch["requests"]) == int(r["offered"]) == int(r["completed"])
            n = sum(len(req["ids"]) for req in batch["requests"])
            assert int(r["failed"]) == 0 and n == int(r["tokens"])
            assert math.isclose(n / batch["elapsed"], float(r["tps"]), rel_tol=1e-8)
            for req in batch["requests"]:
                assert req["status"] == "PASS" and req["ids"]
                key = (r["case"], req["j"], int(r["round"]))
                assert key not in seqs
                seqs[key] = req["ids"]
        assert len(seqs) == 1008
        results[arm] = seqs
        if arm != "H":
            assert sum(float(r["reads"]) for r in w if r["arm"] == arm) == 1008
            assert sum(float(r["read_bytes"]) for r in w if r["arm"] == arm) == 147069075456

    for r in read_csv(H / "independent/outputs.csv"):
        x, y = results[r["ref"]], results[r["arm"]]
        assert x.keys() == y.keys()
        if x is y:
            diffs = sum(x[k, j, i] != x[k, j, i % 3 + 1] for k, j, i in x)
        else:
            diffs = sum(x[k] != y[k] for k in x)
            fixed = [
                (k, j)
                for k, j, i in x
                if i == 1 and all(d[k, j, 1] == d[k, j, 2] == d[k, j, 3] for d in (x, y))
            ]
            assert len(fixed) == int(r["stable_both"])
            assert sum(x[k, j, 1] != y[k, j, 1] for k, j in fixed) == int(r["stable_differences"])
        assert diffs == int(r["different"])
    print(
        "H100 integration: 63/63 windows, 3024/3024 requests, "
        "transfer counts and output comparisons verified."
    )
    return w


def check_medians(w):
    metrics = ("tps", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95", "itl_p95", "e2e_p95")
    cases = sorted({r["case"] for r in w})
    med = {}
    for arm in ("S", "F", "H"):
        for case in cases:
            rows = [r for r in w if (r["arm"], r["case"]) == (arm, case)]
            assert sorted(int(r["round"]) for r in rows) == [1, 2, 3]
            for m in metrics:
                med[arm, case, m] = median(float(r[m]) for r in rows)
    ratios = []
    for case in cases:
        row = []
        for m in metrics[:5]:
            f, s = med["F", case, m], med["S", case, m]
            row.append(f / s if m == "tps" else s / f)
        ratios.append(row)
    assert len(cases) == 7 and sum(x >= 0.95 for row in ratios for x in row) == 26
    assert [cases[i][:2] for i, row in enumerate(ratios) if min(row) >= 0.95] == ["W3", "W4"]
    rates = [row[0] for row in ratios]
    print(f"F/S throughput range: {min(rates):.1%} to {max(rates):.1%}")
    case = "W4-c32-n64"
    w4 = [r for r in w if (r["arm"], r["case"]) == ("F", case)]
    print(
        "W4 F vs H changes:",
        {
            m: f"{(med['F', case, m] / med['H', case, m] - 1) * 100:.1f}%"
            for m in ("tps", "tpot_p95")
        },
    )
    source = {m: next(r["round"] for r in w4 if float(r[m]) == med["F", case, m]) for m in metrics}
    keys = [
        x
        for x in read_jsonl(H / "triton-keys.jsonl")
        if (x["arm"], x["role"], x["fn"]) == ("F", "P", "_gate_sink_kernel")
    ]
    assert len(keys) == 2
    first, second = sorted(keys, key=lambda k: k["time"])
    changed = {k for k, v in first["div16"].items() if second["div16"][k] != v}
    assert changed == {"stride_lse_h"}
    assert first["div16"]["stride_lse_h"] == 16 and second["div16"]["stride_lse_h"] == 0
    events = [
        r
        for r in read_csv(H / "jit-specializations.csv")
        if r["arm"] == "F" and r["phase"] == "formal"
    ]
    assert len(events) == 1 and events[0]["triton_hash"] == second["hash"]
    event = events[0]
    line = (H / "raw/F/P.log").read_text().splitlines()[int(event["line"]) - 1]
    assert event["kernel"] in line and "JIT compilation during inference" in line
    match = [
        r["round"] for r in w4 if int(r["start_ns"]) <= int(event["epoch_ns"]) < int(r["end_ns"])
    ]
    assert match == ["1"] and "1" not in source.values()
    print("W4 producer JIT in round 1. Median rounds:", source)
    routes = read_csv(H / "diagnostics/graph-routes.csv")
    counts = {}
    for r in routes:
        if (r["arm"], r["role"], r["kind"], r["live"], r["physical"], r["ok"]) == (
            "F",
            "D",
            "run",
            "5",
            "8",
            "1",
        ):
            counts[r["stage"]] = counts.get(r["stage"], 0) + int(r["hits"])
    assert counts == {"prelude": 14, "core": 45, "coda": 15}
    print("F 5-to-8 replay counts:", counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions before verifying the archive.")
    check_files()
    check_3080()
    check_medians(check_h100())
