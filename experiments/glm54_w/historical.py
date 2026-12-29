"""Verify archived full W runs and compare them without launching an engine."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import measure, plan, report


@dataclass(frozen=True)
class Reference:
    arm: str
    revision: str
    digest: str
    pattern: str
    variable: str


# Full waves fingerprints from the original profiling preflight.
REFERENCES = {
    "native": Reference(
        "native_tp8",
        "8fe28694950a4752aad50a6176fb35b88664f9fe",
        "c49f3c7ccd68d58ed89271a28ba8b09485185a41258a5546191cffc5e259c557",
        "tp8-full.*",
        "RLT_NATIVE_WORK",
    ),
    "pr315": Reference(
        "rlt_tp8",
        "ff603f6c2123d5387f6e14b6010ab8d30f72731d",
        "2402bff253c5934d93a52501974e09eaba2145697b7c766e7689cfab3b5e976b",
        "p3-315.*",
        "RLT_315_WORK",
    ),
}
PAIRS = (("native", "optimized"), ("pr315", "optimized"), ("native", "pr315"))
DATA_ERRORS = (
    OSError,
    KeyError,
    IndexError,
    ValueError,
    TypeError,
    AttributeError,
    ArithmeticError,
)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read_arm(work, arm, revision, digest=None):
    """Validate the arm, not the parent launcher (one parent was stopped intentionally)."""
    run = work / "run"
    raw = (run / arm / "waves.jsonl").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(not digest or digest == sha, "waves_digest")
    summary = (run / "summary.json").read_bytes()
    data = json.loads(summary)
    require(data["plan"] == "full" and data["product_sha"] == revision, "plan_or_revision")
    job = data["jobs"][arm]
    if digest is None:
        job["source_unchanged"] = data.get("source_unchanged") is True
    require(
        job["plan"] == "full"
        and job["arm"] == arm
        and job["status"] == "PASS"
        and job["phase"] == "done"
        and job["release"] == "PASS"
        and (job["exit"] == 0 or not digest),
        "incomplete_arm",
    )
    require(
        job["corpus"]["inputs_sha256"]
        and job["runtime"]
        and {"kv_blocks", "kv_tokens", "utilization"} <= job["kv"].keys(),
        "missing_inventory",
    )
    cases, repeats = plan.PLANS["full"]
    require(set(job["cases"]) == {c.key for c in cases}, "case_set")
    waves = [json.loads(line) for line in raw.splitlines()]
    require(
        [(w["case"], w["wave"], len(w["requests"])) for w in waves]
        == [
            (c.key, i, c.requests if i else plan.WARMUPS) for c in cases for i in range(repeats + 1)
        ],
        "wave_order_or_size",
    )
    for idx, case in enumerate(cases):
        rows = waves[idx * (repeats + 1) + 1 : (idx + 1) * (repeats + 1)]
        point = job["cases"][case.key]
        metrics = [report.wave_metrics(w) for w in rows]
        require(metrics == point["waves"], "wave_metrics_" + case.key)
        require(
            report.aggregate(metrics, repeats)["median"] == point["median"], "medians_" + case.key
        )
        require([report.work_hash(w) for w in rows] == point["work_hashes"], "work_" + case.key)
    return job, dict(
        status="VERIFIED",
        product=revision,
        parent=data["status"],
        harness=data.get("harness"),
        waves_sha256=sha,
        summary_sha256=hashlib.sha256(summary).hexdigest(),
        inputs=job["corpus"]["inputs_sha256"],
        kv=job["kv"],
        runtime=job["runtime"],
        process_exit=job["exit"],
        peak_allocated_mib=job.get("peak_allocated_mib"),
        sampled_peak_mib=job.get("sampled_peak_mib"),
    )


def load_references(base):
    jobs, sources = {}, {}
    for key, ref in REFERENCES.items():
        explicit = os.environ.get(ref.variable)
        candidates = [Path(explicit)] if explicit else sorted(base.glob(ref.pattern))
        error = "not_found"
        for work in candidates:
            try:
                job, meta = read_arm(work, ref.arm, ref.revision, ref.digest)
            except DATA_ERRORS as exc:
                error = str(exc) if type(exc) is ValueError else type(exc).__name__
                continue
            jobs[key], sources[key] = job, meta
            print(
                key.upper() + "_WAVES_CHECK=MATCH", meta["waves_sha256"], "parent", meta["parent"]
            )
            break
        else:
            sources[key] = dict(status="REVIEW", reason=error)
            print(key.upper() + "_WAVES_CHECK=REVIEW", error, "override", ref.variable)
    return jobs, sources


def compare(jobs):
    result = {}
    for base, candidate in PAIRS:
        if base not in jobs or candidate not in jobs:
            continue
        a, b = jobs[base], jobs[candidate]
        key = candidate + "_vs_" + base
        if a["corpus"] != b["corpus"]:
            result[key] = dict(status="INPUT_MISMATCH")
            continue
        comparison = report.compare_pair("full", a, b)
        # The pinned native and #315 archives are from Server-A-3 only.
        cross_host = candidate == "optimized" and b.get("variant") == "D"
        if cross_host:
            comparison["runtime_matched"] = False
        counts = Counter()
        for case, row in comparison["pairs"].items():
            issues = []
            if cross_host:
                issues.append("different_host_and_schedule_limit")
            if not comparison["runtime_matched"]:
                issues.append("runtime")
            if not comparison["kv_matched"]:
                issues.append("kv")
            if not row["same_work"]:
                issues.append("work")
            for name, job in ((base, a), (candidate, b)):
                point = job["cases"][case]
                if name != "native" and not point.get("replays"):
                    issues.append(name + "_decode")
                if name == "optimized" and job.get("verified_graph_ranks") != list(range(8)):
                    issues.append("capture")
                if name == "optimized" and not job.get("source_unchanged"):
                    issues.append("source")
                issues.extend(point.get("warnings", ()))
            if any(r is None for r in row["ratios"].values()):
                issues.append("metric")
            if issues:
                row["numeric_floor"] = row["c32_candidate"] = None
            label = (
                "DIAGNOSTIC"
                if row["numeric_floor"] is None
                else "AT_OR_ABOVE_0.95"
                if row["numeric_floor"]
                else "BELOW_0.95"
            )
            row.update(screen=label, gaps=issues)
            counts[label] += 1
        comparison.pop("numeric_hits")
        result[key] = dict(status="COMPARED", counts=dict(counts), **comparison)
    return result


def render(data):
    lines = [
        "# GLM-5.4 TP8 + EP8 · full W",
        "Separate runs. Median of three timed waves per case. Latencies in ms.",
        "Ratios favor the candidate above 1. Throughput candidate/base, latency base/candidate.",
        "Screen only. All five ratios must be at least 0.95. No release qualification.",
        "Matching work checks ordered token counts and finish reasons only.",
        "",
    ]
    for name, meta in data["sources"].items():
        if meta["status"] != "VERIFIED":
            lines.append(f"- {name} REVIEW {meta['reason']}")
            continue
        kv = meta["kv"]
        lines.append(
            f"- {name} `{meta['product']}` · {kv['kv_blocks']} blocks / {kv['kv_tokens']} tokens "
            f"at {kv['utilization']} · waves `{meta['waves_sha256']}`"
        )
        if name == "optimized":
            hbm = meta["hbm"]
            lines.append(
                f"- FCFS + prefer_running_core · {len(meta['layouts'])} FULL prefill layouts · "
                f"PIECEWISE widths {meta['piecewise_sizes']} · "
                f"verified ranks {meta['verified_graph_ranks']} · "
                f"source_unchanged={meta['source_unchanged']}"
            )
            lines.append(
                f"- Variant {meta['variant']} · scheduler `{meta['scheduler_cls']}` · "
                f"engine limit {meta['runtime'].get('budget')} · "
                f"scheduled tokens {meta['schedule_limit']} · window {meta['prefill_window']} · "
                f"chunk settings {meta['chunk_settings']}"
            )
            lines.append(
                f"- HBM {hbm.get('status', 'NA')} · sampled minimum free MiB "
                f"{hbm.get('sampled_board_min')} · allocation retries {hbm.get('retry_ranks')}"
            )
    lines += [
        "",
        "## Absolute values",
        "",
        "Case | Arm | tok/s | TTFT50 | TTFT95 | TPOT50 | TPOT95",
        "---|---|---:|---:|---:|---:|---:",
    ]
    for case in plan.REQUIRED:
        for name, values in data["metrics"].items():
            row = values[case.key]
            lines.append(
                " | ".join([case.key, name, *(report.fmt(row[k]) for k in report.METRICS)])
            )
    for pair, table in data["comparisons"].items():
        lines += ["", "## " + pair, ""]
        if table["status"] != "COMPARED":
            lines.append(table["status"])
            continue
        lines += [
            f"runtime_matched={table['runtime_matched']} kv_matched={table['kv_matched']} "
            + str(table["counts"]),
            "",
            "Case | tok/s | TTFT50 | TTFT95 | TPOT50 | TPOT95 | Same work | Screen | Gaps",
            "---|---:|---:|---:|---:|---:|---|---|---",
        ]
        for key, row in table["pairs"].items():
            ratios = ["NA" if v is None else f"{v:.5f}" for v in row["ratios"].values()]
            lines.append(
                " | ".join(
                    [key, *ratios, str(row["same_work"]), row["screen"], ", ".join(row["gaps"])]
                )
            )
    lines += [
        "",
        "## Candidate stream intervals (ms)",
        "",
        "Median of three wave percentiles. Maximum and counts span all measured waves.",
        "event_gap indicates coalesced outputs. Token-level latency is unavailable for those rows.",
        "",
        "Case | Kind | P50 | P95 | P99 | Max | >500 ms | >1 s | Coalesced events",
        "---|---|---:|---:|---:|---:|---:|---:|---:",
    ]
    for key, stats in data["intervals"].items():
        if stats:
            values = [report.fmt(stats[k]) for k in ("p50", "p95", "p99", "max")]
            counts = [str(stats[k]) for k in ("over_500ms", "over_1s", "coalesced")]
            lines.append(" | ".join([key, stats["kind"], *values, *counts]))
    lines += [
        "",
        "## Candidate replay counts per rank",
        "",
        "Prelude / Core 0 / Core 1 / Coda. Warmups and profiling excluded.",
        "Only nonzero prefill buckets are shown. NA means missing evidence.",
        "Counts represent stage replays. Coverage would also require counts of eager groups.",
        "",
    ]

    def counts_text(counts):
        if counts is None:
            return "NA"
        return (
            " ".join(f"{k.split('/')[-1]}={'/'.join(map(str, v))}" for k, v in counts.items())
            or "none"
        )

    for key, row in data["replays"].items():
        lines.append(
            f"- {key} Decode {row['decode']} FULL {counts_text(row['prefill'])} "
            f"PIECEWISE {counts_text(row['piecewise'])}"
        )
    return "\n".join(lines) + "\n"


def build(work):
    jobs, sources = load_references(work.parent)
    job, meta = read_arm(work, "rlt_tp8", plan.PRODUCT)
    jobs["optimized"], sources["optimized"] = job, meta
    meta.update(
        layouts=job["layouts"],
        piecewise_sizes=job.get("piecewise_sizes", []),
        chunk_settings=job.get("chunk_settings"),
        variant=job.get("variant", "NA"),
        schedule_limit=job.get("schedule_limit", "NA"),
        prefill_window=job.get("prefill_window", "NA"),
        scheduler_cls=job.get("scheduler_cls", "NA"),
        verified_graph_ranks=job.get("verified_graph_ranks", []),
        source_unchanged=job["source_unchanged"],
        hbm=job.get("hbm", {}),
    )
    comparisons = compare(jobs)
    complete = len(comparisons) == len(PAIRS) and all(
        c["status"] == "COMPARED" for c in comparisons.values()
    )
    data = dict(
        status="COMPARED" if complete else "PARTIAL",
        sources=sources,
        metrics={n: {k: v["median"] for k, v in j["cases"].items()} for n, j in jobs.items()},
        comparisons=comparisons,
        intervals={k: v.get("intervals") for k, v in job["cases"].items()},
        replays={
            k: dict(
                decode=v.get("replays", "NA"),
                prefill=v.get("prefill"),
                piecewise=v.get("piecewise"),
            )
            for k, v in job["cases"].items()
        },
    )
    measure.write(work / "run/three-way.json", data)
    (work / "run/three-way.md").write_text(render(data))
    print("THREE_WAY=" + data["status"], work / "run/three-way.md")
    return complete
