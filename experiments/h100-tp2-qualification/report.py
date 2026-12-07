"""Render reports from immutable attempt artifacts; keep unrun and incomplete scopes visible."""

from collections import defaultdict
from statistics import median
from plan import GATES, HEAD, write
from validate import read


def render(out, rows, plan, opt):
    issues = []
    statuses = []
    details = defaultdict(list)
    resources = []
    for i, j in enumerate(plan):
        key = f"{i:02d}-{j['gate']}-{j['arm']}"
        row = rows.get(key, {})
        status = row.get("status", "NOT RUN")
        statuses.append((key, status, row.get("path", "")))
        if status != "PASS":
            issues.append(f"{key} — {status}")
        if not row.get("path"):
            continue
        dest = out / row["path"]
        data = dest / "service" / row["armdir"]
        gate = j["gate"]
        details[gate].append(f"- {key} — {status}. Raw files in `{row['path']}`.")
        if (data / "effective-config.json").exists():
            for rank in read(data / "effective-config.json"):
                cap = (
                    read(data / "capacity.json")
                    if (data / "capacity.json").exists()
                    else {}
                )
                resources.append(
                    dict(
                        job=key,
                        gate=gate,
                        arm=j["arm"],
                        round=j.get("round"),
                        budget=j["budget"],
                        rank=rank["rank"],
                        graphs=rank["graph_count"],
                        per_op=rank["per_op"],
                        capture=rank["capture_samples"],
                        model_bytes=rank["model_bytes"],
                        activation_bytes=rank["activation_peak_bytes"],
                        kv_tokens=cap.get("logical_tokens"),
                        blocks=rank["blocks"],
                        cold_start_s=read(data / "ready.json")["wall_s"],
                    )
                )
        for filename in (
            "pressure-summary.json",
            "forced-summary.json",
            "timeline.json",
        ):
            if (data / filename).exists():
                details[gate].append(
                    f"  - [{filename}]({(data / filename).relative_to(out)})"
                )
        if (data / "graph-cost-database.json").exists():
            costs = read(data / "graph-cost-database.json")
            details[gate].append(
                f"  - {len(costs)} stage samples. Actual collective input bytes per rank and CUDA event intervals in [raw data]({(data / 'graph-cost-database.json').relative_to(out)})."
            )
    if "gate-review" in rows:
        issues.append(rows["gate-review"]["reason"])
    planned = {j["gate"] for j in plan}
    issues += [g + " — NOT SELECTED" for g in GATES if g not in planned]
    if any(j.get("role") == "shared" for j in plan):
        issues.append(
            "Shared-sparse hook run. Timings are research evidence; use the independent A/C qualification for production conclusions."
        )
    if any(j["budget"] in ("roomy", "same-kv") for j in plan):
        issues.append("Standalone KV research matrix.")
    if opt.profile == "quick":
        issues.append("Quick profile is smoke evidence only.")
    if opt.arm or opt.workload or opt.kv_budget:
        issues.append(
            "Filtered performance matrix; check coverage before quoting results."
        )
    issues.extend(
        [
            "H100 TP4 not run in this TP2 suite.",
            "MISSING_UPSTREAM_CORPUS: historical ShareGPT corpus.",
        ]
    )
    write(out / "graph-resources.json", resources)
    comparison = []
    for budget in sorted({r["budget"] for r in resources}):
        by_arm = {
            a: [
                r
                for r in resources
                if r["gate"] == "performance"
                and r["arm"] == a
                and r["budget"] == budget
            ]
            for a in "BC"
        }
        if not all(by_arm.values()):
            continue

        def graph(vals):
            return [
                s["bytes"] for r in vals for s in r["capture"] if not s["profile_only"]
            ]

        gb, gc = map(graph, (by_arm["B"], by_arm["C"]))
        if (
            gb
            and gc
            and median(gb)
            and all(any(r["kv_tokens"] for r in by_arm[k]) for k in "BC")
        ):
            b, c = [
                median(r["kv_tokens"] for r in by_arm[k] if r["kv_tokens"])
                for k in "BC"
            ]
            comparison.append(
                f"- {budget}: C vs B median graph bytes/card {median(gc):,.0f} vs {median(gb):,.0f} ({1 - median(gc) / median(gb):.1%} saved); logical KV tokens {c:,.0f} vs {b:,.0f} ({c / b - 1:+.1%})."
            )
    perf = [
        "| Budget | Workload | Arm | Rounds | Median output tok/s |",
        "|---|---|---|---:|---:|",
    ]
    if (out / "performance-summary.json").exists():
        for r in read(out / "performance-summary.json"):
            for a, tok in r["median_tok_s"].items():
                perf.append(
                    f"| {r['budget']} | {r['wave']} | {a} | {r['rounds'][a]} | {tok:.2f} |"
                )
        perf += ["", "See [paired ratios and tail deltas](performance-summary.json)."]

    if any(j.get("role") in ("shared", "same-kv") for j in plan):
        perf[:0] = [
            "Experimental runtime switching. Production throughput requires the independent-start matrix.",
            "",
        ]
        if (out / "shared-production-checks.json").exists():
            perf += [
                "",
                "[Cold OFF/ON token, path and throughput comparisons](shared-production-checks.json)",
            ]

    def doc(name, heading, body):
        (out / name).write_text(
            "# "
            + heading
            + "\n\n"
            + "\n".join(body or ["No measurements available."])
            + "\n"
        )

    for name, key in [
        ("CORRECTNESS", "correctness"),
        ("PERFORMANCE", "performance"),
        ("GRAPH-RESOURCE", "resources"),
        ("NVLINK-COST", "graph-cost"),
        ("LIFECYCLE", "lifecycle"),
        ("NCCL-FAIL-STOP", "fail-stop"),
        ("REMAINING-ISSUES", "issues"),
    ]:
        body = details[key]
        if key == "issues":
            body = issues
        elif key == "performance":
            body = perf + [""] + body
        elif key == "resources":
            body = comparison + [
                "",
                "[Per-rank startup samples](graph-resources.json). Capture returns the runtime allocator delta. Cold start includes weight loading, JIT and service readiness.",
            ]
        elif key == "correctness":
            body = details["tp1"] + body
            for g in ("tp1", "correctness"):
                if (out / (g + "-comparisons.json")).exists():
                    body.append(f"- [Matched tensor comparisons]({g}-comparisons.json)")
        elif key == "graph-cost":
            body = body + [
                "",
                "Event intervals around collectives may overlap computation. Input payload is per-rank logical data. NVLink wire bytes and exposed critical-path latency require separate counters/profiling.",
            ]
        doc("TP2-" + name + ".md", "TP2 " + name, body)
    table = ["| Attempt | Execution | Evidence |", "|---|---|---|"] + [
        f"| {k} | {s} | {p} |" for k, s, p in statuses
    ]
    doc(
        "TP2-QUALIFICATION-REPORT.md",
        "H100 TP2 qualification",
        ["Profile: " + opt.profile, ""] + table + ["", "## Open items", ""] + issues,
    )
    doc(
        "PR257-H100-UPDATE.md",
        "Draft H100 TP2 test update",
        [f"Head `{HEAD}`. Profile `{opt.profile}`.", ""]
        + table
        + [""]
        + perf
        + [""]
        + comparison
        + ["", "## Limitations", ""]
        + issues,
    )
