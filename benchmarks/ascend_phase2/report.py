"""Rebuild phase-2 evidence and formal pairs from the manifest."""

import csv
import json
from collections import Counter, defaultdict
from statistics import median

from benchmarks.ascend_single_fia_report import first_diff
from benchmarks.incremental_prefix_hash import save


def status(states):
    states = set(states)
    for value in ("FAIL", "INCOMPLETE", "DIAGNOSTIC", "SKIP"):
        if value in states:
            return value
    return "PASS" if states else "INCOMPLETE"


def compare_outputs(a, b):
    if len(a) != len(b):
        return dict(request_count=[len(a), len(b)])
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        for field in ("ids", "depths"):
            d = first_diff(left[field], right[field])
            if d:
                return dict(request=i, field=field, **d)
        if left["finish"] != right["finish"]:
            return dict(request=i, field="finish", values=[left["finish"], right["finish"]])
    return None


def row_pair(a, b):
    left, right = a["data"], b["data"]
    same_input = left["input_sha"] == right["input_sha"]
    identity = ("card", "local", "chip", "affinity", "cann", "torch", "torch_npu", "hf32")
    same_device = all(a["identity"][k] == b["identity"][k] for k in identity)
    controls = (
        "pool",
        "resident_limit",
        "budget",
        "block",
        "chunk",
        "precision",
        "hf32",
        "scheduler",
    )
    fair = (
        same_input
        and same_device
        and all(left["config"][k] == right["config"][k] for k in controls)
    )
    exec_a, exec_b = (v["config"]["execution"] for v in (left, right))
    fair &= all(exec_a[k] == exec_b[k] for k in exec_a.keys() & exec_b.keys())
    diff = compare_outputs(left["outputs"], right["outputs"])
    verdict = "FAIL" if not fair else "DIAGNOSTIC" if diff else "PASS"
    metrics = {}
    for k in (
        "output_tok_s",
        "input_output_tok_s",
        "request_s",
        "prefill_tok_s",
        "wall_s",
        "inclusive_request_s",
        "inclusive_wall_s",
        "inclusive_output_tok_s",
        "peak_allocated_bytes",
    ):
        old, new = left[k], right[k]
        metrics[k] = dict(
            left=old, right=new, delta=new - old, pct=100 * (new / old - 1) if old else None
        )
    for k in ("ttft", "tpot", "e2e", "itl"):
        for stat in ("mean", "p50", "p95", "p99"):
            old, new = (v["latency"][k][stat] for v in (left, right))
            metrics[f"{k}_{stat}_ms"] = dict(
                left=old, right=new, delta=new - old, pct=100 * (new / old - 1) if old else None
            )
    return dict(status=verdict, equal_controls=fair, first_difference=diff, metrics=metrics)


def table(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate(out, threshold=5.0):
    m = json.loads((out / "manifest.json").read_text())
    rows, files, items = {}, {}, []
    for j in m.get("jobs", []):
        name = j["name"]
        path = out / (name + ".json")
        x = (
            json.loads(path.read_text())
            if path.exists()
            else dict(status="INCOMPLETE", reason="missing result")
        )
        rows[name] = x["status"]
        files[name] = x
        items.append(
            dict(
                job=name,
                kind=j["kind"],
                status=x["status"],
                evidence=path.name,
                reason=x.get("reason", ""),
            )
        )
    pairs = []
    groups = {}
    numbers = []
    audit_comparisons = []
    for case in ("W1", "W2", "W3", "W4", "W5"):
        planned = [j for j in m.get("jobs", []) if j["kind"] == "time" and j["case"] == case]
        unstable = set()
        for arm in "ABCD":
            names = [j["name"] for j in planned if j["arm"] == arm] + [f"{case}-audit-{arm}"]
            ok = [files[n]["data"] for n in names if rows.get(n) == "PASS"]
            if not ok:
                continue
            for other in ok[1:]:
                inconsistent = (
                    ok[0]["input_sha"] != other["input_sha"]
                    or ok[0]["hits"] != other["hits"]
                    or ok[0]["spans"] != other["spans"]
                    or ok[0]["fia"] != other["fia"]
                    or compare_outputs(ok[0]["outputs"], other["outputs"]) is not None
                )
                if inconsistent:
                    unstable.add(arm)
            audit_comparisons.append(
                dict(case=case, arm=arm, observations=len(ok), consistent=arm not in unstable)
            )
        for rnd in sorted({j["round"] for j in planned}):
            for label in ("AB", "BC", "CD", "AD"):
                names = [f"{case}-r{rnd}-{a}" for a in label]
                if any(rows.get(n) != "PASS" for n in names):
                    continue
                r = row_pair(*(files[n] for n in names))
                audits = [f"{case}-audit-{arm}" for arm in label]
                missing = [name for name in audits if rows.get(name) != "PASS"]
                if missing and r["status"] != "FAIL":
                    r.update(status="INCOMPLETE", unverified_audits=missing)
                if unstable.intersection(label) and r["status"] == "PASS":
                    r.update(status="DIAGNOSTIC", repeat_or_audit_difference=True)
                pairs.append(dict(case=case, round=rnd, pair=label, **r))
        for label in ("AB", "BC", "CD", "AD"):
            valid = [
                r
                for r in pairs
                if r["case"] == case and r["pair"] == label and r["status"] == "PASS"
            ]
            if not valid:
                continue
            g = {}
            for k in valid[0]["metrics"]:
                vals = [p["metrics"][k]["pct"] for p in valid if p["metrics"][k]["pct"] is not None]
                if vals:
                    g[k] = dict(
                        n=len(vals), median_pct=median(vals), min_pct=min(vals), max_pct=max(vals)
                    )
            flag = (
                label == "AB"
                and len(valid) >= 2
                and (
                    all(p["metrics"]["output_tok_s"]["pct"] < -threshold for p in valid)
                    or all(p["metrics"]["ttft_p50_ms"]["pct"] > threshold for p in valid)
                )
            )
            if flag:
                for p in valid:
                    p["status"] = "DIAGNOSTIC"
            groups[f"{case}-{label}"] = dict(
                status="DIAGNOSTIC" if flag else "PASS",
                diagnostic_equal_output_stats=g if flag else {},
                formal={} if flag else g,
            )
    seeds = {j["seed"] for j in m.get("jobs", []) if j["kind"] == "matrix"}
    for seed in sorted(seeds):
        names = [f"seed-{seed}-{arm}" for arm in "ABCD"]
        if not all(rows.get(n) == "PASS" for n in names):
            continue
        records = [files[n]["data"] for n in names]
        for case in records[0]:
            rs = [r[case] for r in records]
            structural = len({r["fixture_sha"] for r in rs}) != 1 or any(
                r["hits"] != r["expected_hits"] for r in rs
            )
            for left, right in ((0, 1), (1, 2), (1, 3), (2, 3)):
                d = compare_outputs(rs[left]["outputs"], rs[right]["outputs"])
                numbers.append(
                    dict(
                        seed=seed,
                        case=case,
                        pair="ABCD"[left] + "ABCD"[right],
                        status="FAIL" if structural else "DIAGNOSTIC" if d else "PASS",
                        first_difference=d,
                    )
                )
    reg = {}
    if all("data" in files.get("npu-tests-" + a, {}) for a in "AB"):
        from benchmarks.ascend_phase2.checks import regression_compare

        reg = regression_compare(*(files["npu-tests-" + a]["data"] for a in "AB"))
    checks = out / "checks.json"
    local = json.loads(checks.read_text()) if checks.exists() else {}
    local_rows = local.get("rows", {})
    items.extend(
        dict(
            job=name,
            kind=m["mode"],
            status=v["status"],
            evidence="checks.json",
            reason=v.get("reason", ""),
        )
        for name, v in local_rows.items()
    )
    # Attribute the NPU pytest XML by file without promoting skipped cases to passing evidence.
    category = {}
    from benchmarks.ascend_phase2.plan import CATEGORIES

    for cat, paths in CATEGORIES.items():
        types = {
            "function": ["matrix", "dialogue", "boundary"],
            "numeric": ["matrix", "dialogue", "hf", "fia"],
            "performance": ["time", "audit"],
            "boundaries": ["boundary", "stability"],
            "compatibility": ["npu-tests"],
            "regression": ["npu-tests"],
            "stability": ["stability"],
        }[cat]
        selected = [v["status"] for v in items if v["kind"] in types]
        suites = [local_rows.get("candidate", {}), files.get("npu-tests-B", {}).get("data", {})]
        nodes = {
            n: v["status"]
            for suite in suites
            for n, v in suite.get("tests", {}).items()
            if any(
                n.startswith(path[:-3].replace("/", ".") + "::")
                for path in paths
                if path.endswith(".py")
            )
        }
        if cat == "compatibility":
            selected = []
        if nodes:
            selected.append(
                "FAIL"
                if "FAIL" in nodes.values()
                else "PASS"
                if "PASS" in nodes.values()
                else "SKIP"
            )
        if cat == "numeric":
            selected += [v["status"] for v in numbers]
        if cat == "performance":
            selected += [v["status"] for v in pairs]
        if cat == "regression":
            selected += [v["status"] for v in local_rows.values()]
        category[cat] = dict(
            status=status(selected) if selected else "NOT_RUN",
            sources=paths,
            pytest_counts={k: list(nodes.values()).count(k) for k in ("PASS", "FAIL", "SKIP")},
        )
    by_input = defaultdict(list)
    for r in numbers:
        by_input[r["seed"], r["case"]].append(r["status"])
    counts = {
        "categories": Counter(r["status"] for r in category.values()),
        "jobs": Counter(r["status"] for r in items),
        "performance_pairs": Counter(r["status"] for r in pairs),
        "numerical_pairs": Counter(r["status"] for r in numbers),
        "numerical_inputs_compared": Counter(status(states) for states in by_input.values()),
    }
    summary = dict(
        scope_status=status([x["status"] for x in items + pairs + numbers]),
        mode=m["mode"],
        host=m["host"],
        categories=category,
        status_counts=counts,
        jobs=items,
        performance_pairs=pairs,
        formal_groups=groups,
        audit_repeats=audit_comparisons,
        numerical=numbers,
        npu_regression=reg,
        known_history="P1-07 BF16 diagnostics retained; cause unresolved",
    )
    save(out / "summary.json", summary)
    table(out / "jobs.csv", items, ("kind", "job", "status", "reason", "evidence"))
    table(out / "numerical.csv", numbers, ("seed", "case", "pair", "status", "first_difference"))
    perf = [
        dict(case=r["case"], round=r["round"], pair=r["pair"], status=r["status"], metric=k, **v)
        for r in pairs
        for k, v in r["metrics"].items()
    ]
    table(
        out / "performance.csv",
        perf,
        ("case", "round", "pair", "status", "metric", "left", "right", "delta", "pct"),
    )
    arms = []
    for j in m.get("jobs", []):
        if j["kind"] not in ("time", "audit") or rows[j["name"]] != "PASS":
            continue
        r = files[j["name"]]["data"]
        a = r["audit"] or {}
        arms.append(
            dict(
                job=j["name"],
                arm=j["arm"],
                case=j["case"],
                mode=j["kind"],
                **{
                    k: r[k]
                    for k in (
                        "rows",
                        "chunks",
                        "fia",
                        "sdpa",
                        "hit_rate",
                        "primer_s",
                        "wall_s",
                        "inclusive_wall_s",
                        "output_tok_s",
                        "inclusive_output_tok_s",
                        "request_s",
                        "prefill_tok_s",
                        "input_output_tok_s",
                        "peak_allocated_bytes",
                        "pool_bytes",
                    )
                },
                hits=json.dumps(r["hits"]),
                mean_residents=a.get("resident_mean"),
                peak_residents=a.get("peak_resident"),
                peak_active_blocks=a.get("peak_active_blocks"),
                peak_occupied_blocks=a.get("peak_occupied_blocks"),
                queue_ms=a.get("queue_ms"),
                publication=a.get("publication"),
                publication_ms=a.get("publication_ms"),
                reclaimed_physical=a.get("reclaimed_physical"),
                unreachable=a.get("unreachable_by_history"),
                **{
                    f"{k}_{stat}_ms": value
                    for k, stats in r["latency"].items()
                    for stat, value in (stats or {}).items()
                },
            )
        )
    table(out / "arms.csv", arms, list(arms[0]) if arms else ["job", "arm", "case", "mode"])
    lines = [
        "# Ascend Prefix Cache acceptance",
        "",
        f"Requested scope on {m['host']} **{summary['scope_status']}**",
        "",
        "| Category | Local scope |",
        "|---|---|",
        *(f"| {c} | {r['status']} |" for c, r in category.items()),
        "",
    ]
    for unit, totals in counts.items():
        if totals:
            labels = ", ".join(f"{n} {label}" for label, n in sorted(totals.items()))
            lines.append(f"- {unit} ({sum(totals.values())}): {labels}")
    lines += [
        "",
        "W-series A = upstream OFF, B = candidate OFF, C = candidate cold cache, "
        "D = candidate shortened primer. Changes are relative to the left arm.",
        "Matrix D uses its historical donor. Dialogue A/B/C use the candidate with "
        "cache off, prompt-only publication and generated-history publication respectively.",
        "",
        "| Workload pair | Equal-output target output tok/s change | Pairs used |",
        "|---|---:|---:|",
    ]
    for key, g in groups.items():
        v = g["formal"].get("output_tok_s")
        lines.append(
            (
                f"| {key} | {v['median_pct']:+.2f}% "
                f"({v['min_pct']:+.2f} to {v['max_pct']:+.2f}) | {v['n']} |"
            )
            if v
            else f"| {key} | DIAGNOSTIC | 0 |"
        )
    lines += [
        "",
        "See numerical.csv, performance.csv and summary.json for divergent and paired data.",
        "P1-07 historical BF16 diagnostics remain open.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary
