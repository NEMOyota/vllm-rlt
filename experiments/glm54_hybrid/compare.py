"""Offline, paired one-wave screening. Host Python 3.9+, no model or containers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_difference(left, right):
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        None if len(left) == len(right) else min(len(left), len(right)),
    )


def config_key(report):
    settings = (
        "async_scheduling",
        "max_len",
        "max_seqs",
        "chunk",
        "kv_dtype",
        "automatic",
        "utilization",
        "mode",
        "sizes",
    )
    return [tuple(rows.get(k) for k in settings) for rows in report["inventory"]]


def compare(candidate, base):
    if candidate["arm"] != "C" or base["arm"] not in ("N", "B"):
        raise ValueError("expected C versus N or B")
    gaps = []
    for key in ("manifest", "revision", "warmup", "waves", "input_kind", "schema"):
        if candidate.get(key) != base.get(key):
            gaps.append(key)
    for r in (candidate, base):
        if r.get("runtime_gaps"):
            gaps.append(r["arm"] + "_run")
        host = r["host"]
        if host["child_exit"] or host["release"] != "PASS":
            gaps.append(r["arm"] + "_host")
    cc = config_key(candidate)
    if not cc or not all(k == cc[0] for k in config_key(base) + cc):
        gaps.append("runtime")
    kv_match = candidate["inventory"][0]["kv_tokens"] == base["inventory"][0]["kv_tokens"]
    if base["arm"] == "N" and not kv_match:
        gaps.append("kv_capacity")
    result = dict(
        scope="one_wave",
        base=base["arm"],
        gaps=gaps,
        kv_match=kv_match,
        checks=[candidate.get("checks"), base.get("checks")],
        cases={},
    )
    for key, c in candidate["cases"].items():
        b = base["cases"].get(key, {})
        if not (b.get("status") == c["status"] == "COLLECTED"):
            result["cases"][key] = {"status": "INCOMPLETE"}
            continue
        same = c["inputs"] == b["inputs"] and c["lengths"] == b["lengths"]

        def ratio(n, d):
            return round(n / d, 5) if n is not None and d else None

        result["cases"][key] = dict(
            status="SCREEN" if same and not gaps else "DIAGNOSTIC",
            same_work=same,
            same_output=c["outputs"] == b["outputs"],
            tok_s=ratio(c["tok_s"], b["tok_s"]),
            **{
                name: [ratio(n, d) for n, d in zip(b[name], c[name])]
                for name in ("ttft", "tpot", "itl")
            },
        )
    if base["arm"] == "N":
        a, b = (r["functional"][0]["requests"] for r in (candidate, base))
        result["first_difference_zero_based"] = {
            k: first_difference(a[k]["ids"], b[k]["ids"])
            for k in a.keys() & b.keys()
            if k != "abort"
        }
    return result


def compare_cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="one node-0 feedback per arm")
    args = parser.parse_args(argv)
    reports = {}
    for path in args.files:
        data = json.loads(path.read_bytes())
        if not all(k in data for k in ("arm", "host", "inventory", "functional", "cases")):
            parser.error(f"{path.name}: incomplete report")
        if data["arm"] in reports or data["host"]["node"] != 0:
            parser.error("supply only one node-0 report per arm, not both replicas")
        reports[data["arm"]] = data
    if "C" not in reports or len(reports) < 2:
        parser.error("C and at least one of N or B required")
    c = reports.pop("C")
    print(json.dumps({name: compare(c, r) for name, r in reports.items()}, indent=2))
    return 0
