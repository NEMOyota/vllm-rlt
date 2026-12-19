"""Print one GitHub-readable table per workload with the original vLLM units."""

from compare import (
    OUT,
    SETS,
    PRIMARY,
    QUEUE,
    PROBES,
    GATES,
    COLUMNS,
    capacity,
    rows,
    save,
)

PLAIN = {
    "W1": "C1 · 128/128",
    "CB8": "Fixed C8",
    "V8": "Variable C8",
    "W3": "C1 · 4096/128",
    "Decode": "C1 · 1024/512",
    "Mixed-C8": "Mixed C8",
    "Dynamic-C64": "Dynamic C64",
    "Dynamic-C128": "Dynamic C128",
    "overlap": "Short first",
    "longfront": "Two long first",
    "pressure": "11 long + 5 short",
    "arrivals": "Staggered",
    "L65": "C1 · 65/4",
    "L72": "C1 · 72/4",
}
NAMES = dict(output_tps="Output tok/s", completed_rps="Requests/s")
for m in COLUMNS[2:]:
    stem = m.split("_")[-1]
    if stem.endswith(("50", "95")):
        key = {"firstgap": "Gap 1→2", "early": "Time 1→8", "t8": "Time to #8"}[
            stem[:-2]
        ]
        NAMES[m] = key + " P" + stem[-2:]
    else:
        NAMES[m] = " ".join(m.split("_")[-3:-1]).upper()


def table_loads(run, phase, arms, index, data):
    heading = "Study 01" if run == "joint" else "Study 02"
    heading += " · " + phase.replace("_", " ") + f" · {capacity(phase):,} blocks"
    lines = ["## " + heading, ""]
    if run == "pair":
        lines += [
            "A is the **historical** Study 01 "
            + ("tight KV" if "tight" in phase else "main")
            + " measurement. The last column compares G1 with the F service in this order.",
            "",
        ]
    else:
        lines += [
            "A was measured in the same service sequence as the other arms in this section.",
            "",
        ]
    for w in PRIMARY + QUEUE + PROBES:
        available = [a for a in arms if (run, phase, a, w, "output_tps") in data]
        if not available:
            continue
        title = PLAIN[w]
        if w in PROBES:
            title += " · boundary probe"
        if w in QUEUE:
            title += " · arrival trace"
        lines += [f"<details>\n<summary>{title}</summary>", ""]
        for group in ("all", "short", "long"):
            rest = group + "_" if group != "all" else ""
            select = [
                k
                for k in COLUMNS
                if (k.startswith(rest) if rest else not k.startswith(("short", "long")))
            ]
            metrics = [k for k in select if (run, phase, available[0], w, k) in data]
            if not metrics:
                continue
            cols = [
                "Measure · " + group,
                "A" if run == "joint" else "Historical A",
            ] + available
            if run == "pair":
                cols.append("G1 vs F")
            lines += [
                "| " + " | ".join(cols) + " |",
                "|---|" + "---:|" * (len(cols) - 1),
            ]
            for k in metrics:
                item = data[run, phase, available[0], w, k]
                name = NAMES[k]
                if k in GATES and w in PRIMARY:
                    name = "**" + name + "**"
                row = [name, f"{float(item['native']):,.2f}"]
                for a in available:
                    r = data[run, phase, a, w, k]
                    pct = float(r["native_pct"])
                    s = f"{float(r['median']):,.2f} ({pct:.1f}%)"
                    row.append(s if pct >= 95 else "**" + s + "**")
                if run == "pair":
                    row.append(f"{index[phase, w, k]:+.2f}%")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")
        lines += ["</details>", ""]
    return lines


def pages():
    index = {
        (r["phase"], r["workload"], r["metric"]): float(r["improvement_pct"])
        for r in rows(OUT / "scheduling.csv")
        if r["run"] == "pair"
    }
    data = {
        (r["run"], r["phase"], r["arm"], r["workload"], r["metric"]): r
        for r in rows(OUT / "attainment.csv")
    }
    assert len(data) == 6966
    for run, path in [("joint", "JOINT.md"), ("pair", "RETEST.md")]:
        title = (
            "Joint study · nine configurations"
            if run == "joint"
            else "Retest · F and first-decode lookahead"
        )
        lines = [
            "# " + title,
            "",
            "[Wiki](README.md) · [Joint](JOINT.md) · [Retest](RETEST.md) · [Limitations](LIMITATIONS.md) · [Fairness](FAIRNESS.md) · [Coverage](data/comparison/coverage.csv)",
            "",
            "Open a workload to see three-window medians. Times are in **ms**. Parentheses show attainment against native vLLM. Rates use candidate / A and times use A / candidate. Bold metric names identify the five primary measures on eight serving workloads. Bold **values** flag scores below 95% for inspection, including supplementary measures. Each percentile is computed within a window first.",
            "",
            "Short prompts have up to 256 tokens. Time to #8 starts at client submission. Time 1→8 starts at the first token. A request with fewer than eight tokens has no early series. Tiny cohorts and P99 values are descriptive.",
            "",
        ]
        if run == "pair":
            lines += [
                "**There was no fresh A in this retest.** Historical ratios give context only. Positive changes in the last column mean faster output or shorter times.",
                "",
            ]
        else:
            lines += [
                "C = #257. D adds #292 to C, E adds #293 to C. F combines the three. G1, G2 and G3 are PR4 (benPR) settings on F. Missing arms had no measurement.",
                "",
            ]
        for phase in ["main", "reverse", "tight"] + (
            ["tight_reverse"] if run == "pair" else []
        ):
            lines.extend(
                table_loads(
                    run,
                    phase,
                    ["B", "C", "D", "E", "F", "G1", "G2", "G3"]
                    if run == "joint"
                    else ["F", "G1"],
                    index,
                    data,
                )
            )
        (OUT.parents[1] / path).write_text("\n".join(lines).rstrip() + "\n")


def resources():
    details = []
    for run, path in SETS.items():
        memory = rows(path / "gpu-memory.csv")
        series = rows(path / "gpu-windows.csv")
        for svc in rows(path / "startup.csv"):
            phase, arm = svc["phase"], svc["arm"]
            s = dict(
                run=run,
                phase=phase,
                arm=arm,
                ready_s=svc["ready_s"],
                blocks=svc["blocks"],
                tokens=svc["tokens"],
                rlt_graphs=svc["rlt_graphs"],
                preemptions=svc["preemptions"],
            )
            for dev in ["0", "1"]:
                for t in ["ready", "after"]:
                    [mem] = [
                        r
                        for r in memory
                        if (r["phase"], r["arm"], r["snapshot"], r["index"])
                        == (phase, arm, t, dev)
                    ]
                    s[f"gpu{dev}_{t}_MiB"] = mem["memory.used"]
                batch = [
                    r
                    for r in series
                    if (r["phase"], r["arm"], r["gpu"]) == (phase, arm, dev)
                ]
                n = sum(int(r["samples"]) for r in batch)
                s[f"gpu{dev}_samples"] = n
                s[f"gpu{dev}_util_pct"] = round(
                    sum(
                        float(r["util_pct"]) * int(r["samples"])
                        for r in batch
                        if r["samples"] != "0"
                    )
                    / n,
                    2,
                )
            details.append(s)
    assert len(details) == 26
    save("resources", details)


if __name__ == "__main__":
    pages()
    resources()
