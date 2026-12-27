"""Compare a completed RLT arm with an earlier, independently completed Native arm."""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

work, pin, native, harness = sys.argv[1:]
run = Path(work) / "run"
sys.path.insert(0, str(run.parent / "tools"))

from experiments.glm54_w import plan, report  # noqa: E402


def read(p):
    return json.loads(p.read_bytes())


def require(ok, why):
    if not ok:
        raise ValueError(why)


s = read(run / "summary.json")
require(
    s["product_sha"] == pin
    and s["plan"] == "full"
    and s["status"] == "COLLECTED"
    and set(s["jobs"]) == {"rlt_tp8"},
    "unexpected_product_or_arm",
)
r = s["jobs"]["rlt_tp8"]
keys = {c.key for c in plan.REQUIRED}


def complete(j, arm):
    return (
        j["plan"] == "full"
        and j["arm"] == arm
        and j["status"] == "PASS"
        and j["phase"] == "done"
        and j["release"] == "PASS"
        and j["exit"] == 0
        and set(j["cases"]) == keys
        and all(
            len(c["waves"]) == len(c["work_hashes"]) == 3 and all(h for h in c["work_hashes"])
            for c in j["cases"].values()
        )
    )


require(complete(r, "rlt_tp8"), "incomplete_rlt")
folder = run / "rlt_tp8"
with (folder / "waves.jsonl").open() as f:
    pairs = [(w["case"], w["wave"], len(w["requests"])) for w in map(json.loads, f)]
require(
    pairs == [(c.key, i, c.requests if i else 8) for c in plan.REQUIRED for i in range(4)],
    "incomplete_waves",
)
print("RLT_ONLY=COLLECTED CASES=14 WARMUP_WAVES=14 TIMED_WAVES=42")
try:
    ranks = read(folder / "initial-ranks.json")
    graph = sorted(x["rank"] for x in ranks) == list(range(8)) and all(
        x["mode"] == "FULL_DECODE_ONLY"
        and x["sizes"] == plan.SIZES
        and x["backend_evidence"]["dispatch"] == ["NONE"] * 4
        and x["backend_evidence"]["graph_config"]
        == x["backend_evidence"]["model_mode"]
        == x["mode"]
        and x["backend_evidence"]["graphs"] == 4 * len(plan.SIZES)
        for x in ranks
    )
    print("GRAPH_CONFIG=" + ("PASS" if graph else "REVIEW"))
except Exception as exc:
    graph = False
    print("GRAPH_CONFIG=REVIEW", type(exc).__name__)
try:
    src = Path(native) / "run" / "summary.json"
    raw = src.read_bytes()
    old = json.loads(raw)
    # Both verified W launchers use the same full workload, input IDs and metric definitions.
    # The parent can be STOPPED after the Native arm completed successfully.
    source_sha = old["product_sha"]
    require(
        old["plan"] == "full"
        and source_sha in (harness, "8fe28694950a4752aad50a6176fb35b88664f9fe"),
        "historical_plan_or_version",
    )
    print("NATIVE_SOURCE_SHA=" + source_sha, "PARENT=" + old["status"])
    n = old["jobs"]["native_tp8"]
    require(complete(n, "native_tp8"), "incomplete_native")
    require(r["corpus"]["inputs_sha256"] and n["corpus"] == r["corpus"], "different_inputs")
    historical_waves = src.parent / "native_tp8" / "waves.jsonl"
    verified = False
    wave_digest = "unavailable"
    try:
        previous = historical_waves.read_bytes()
        wave_digest = hashlib.sha256(previous).hexdigest()
        waves = [json.loads(row) for row in previous.splitlines()]
        verified = (
            wave_digest.startswith(os.environ.get("RLT_NATIVE_WAVES_PREFIX", "").lower())
            and [(w["case"], w["wave"], len(w["requests"])) for w in waves] == pairs
        )
        if verified:
            for w in waves:
                if not w["wave"]:
                    continue
                case = n["cases"][w["case"]]
                i = w["wave"] - 1
                work_rows = [(req["output"], req["finish"]) for req in w["requests"]]
                work_hash = hashlib.sha256(json.dumps(work_rows).encode()).hexdigest()
                if (
                    work_hash != case["work_hashes"][i]
                    or report.wave_metrics(w) != case["waves"][i]
                ):
                    verified = False
                    break
    except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError):
        verified = False
    print("NATIVE_WAVES_CHECK=" + ("MATCH" if verified else "REVIEW"), wave_digest)
    cmp = report.compare("full", {"native_tp8": n, "rlt_tp8": r})
    lines = [
        "# Historical Native vs fresh RLT | separate runs",
        f"Native source {src.parent.parent.name}  commit {source_sha}  parent {old['status']}",
        f"Native waves SHA256 {wave_digest}  wave metadata and metrics match={verified}",
        f"W harness based on {harness}",
        "Historical summary SHA256 " + hashlib.sha256(raw).hexdigest(),
        f"RLT product {pin}  inputs {r['corpus']['inputs_sha256']}",
        f"runtime_matched={cmp['runtime_matched']} kv_matched={cmp['kv_matched']} "
        f"graph_config_ok={graph}",
        "Native KV " + json.dumps(n["kv"]) + "  RLT KV " + json.dumps(r["kv"]),
        "Medians of three waves. Latencies in ms. Throughput R/N, latency N/R.",
        "case | Native tok/s TTFT50/95 TPOT50/95 | RLT same | ratios | same_work | screen",
    ]
    counts = Counter()
    for key, v in cmp["pairs"].items():
        label = (
            "DIAGNOSTIC"
            if not graph
            or not verified
            or not r["cases"][key].get("replays")
            or not v["same_work"]
            or v["numeric_floor"] is None
            else "AT_OR_ABOVE_0.95"
            if v["numeric_floor"]
            else "BELOW_0.95"
        )
        counts[label] += 1

        def row(m):
            return " ".join(report.fmt(m[k]) for k in report.METRICS)

        lines.append(
            " | ".join(
                (
                    key,
                    row(n["cases"][key]["median"]),
                    row(r["cases"][key]["median"]),
                    row(v["ratios"]),
                    str(v["same_work"]),
                    label,
                )
            )
        )
    lines += [
        str(dict(counts)),
        "Diagnostic screen only. Check runtime versions and weight provenance separately.",
    ]
    (run / "historical.md").write_text("\n".join(lines) + "\n")
    print("HISTORICAL=COMPARED", dict(counts), run / "historical.md")
except Exception as exc:
    print("HISTORICAL=UNAVAILABLE", type(exc).__name__, str(exc)[:160], "RLT results retained")
