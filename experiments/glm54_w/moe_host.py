"""Separate engines per native MoE configuration. Export after release."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from . import ablate, host, measure, moe_collectives, moe_report, moe_run, p12_report, v3_memory
from . import ablation_plan as ap

DEFAULT = ("AIV", 1024)


def probe(cid):
    source = Path(__file__).with_name("moe_probe.py").read_bytes()
    try:
        raw = subprocess.check_output(
            ["docker", "exec", "-i", cid, "python3", "-B", "-"], input=source, timeout=60
        )
        return json.loads(raw.splitlines()[-1])
    except p12_report.ERRORS as exc:
        return dict(gap=type(exc).__name__)


def window_summary(item, rows):
    summary = p12_report.summarize(item, rows)
    kernels = [rows.get(i, {}).get("kernels", {}) for i in p12_report.RANKS]
    for key in (
        "mega_named_rows",
        "gmm_union_ms",
        "gmm_collective_overlap_ms",
        "shared_union_ms",
        "shared_gmm_overlap_ms",
    ):
        summary[key] = [row.get(key) for row in kernels]
    named = [row.get("named_union_ms", {}) for row in kernels]
    summary["named_union_ms"] = {k: [v.get(k) for v in named] for k in sorted(set().union(*named))}
    if rows.get(0, {}).get("stages"):
        stages = [s for s in rows[0]["stages"] if s["target"]]
        summary["target_rows"] = [len(s["spans"]) for s in stages]
        summary["target_route"] = [s["route"] for s in stages]
        # Includes interleaving, request lengths and positions. Never compare
        # two differently sized decode cohorts as identical work.
        layout = [(s["stage"], s["target"], s["route"], s["spans"]) for s in rows[0]["stages"]]
        summary["shape"] = hashlib.sha256(json.dumps(layout).encode()).hexdigest()[:16]
    return summary


def export(cid, root):
    folder = root / "run/rlt_tp8"
    dest = folder / "profile"
    progress = host.progress(dest)
    p15 = "decode_load_valid" in progress
    result = dict(
        status="REVIEW",
        windows={},
        profile_hbm=v3_memory.profile_hbm(folder),
        issues=progress.get("issues", {}),
    )
    probes = [("prefill", "load", ap.PW_BUDGET)]
    expected = {"prefill", "decode"}
    if p15:
        probes.append(("decode", "decode_load", moe_run.DECODE_LOAD.requests))
        expected.update(("prefill_full", "decode_full"))
    for label, stem, tokens in probes:
        if not progress.get(stem + "_valid"):
            result["issues"][stem] = "probe_incomplete"
            continue
        try:
            rows = json.loads((dest / (stem + ".json")).read_bytes())
            result[label + "_assignments"] = moe_report.loads(rows, tokens)
        except p12_report.ERRORS as exc:
            result["issues"][stem] = (
                str(exc)[:80] if isinstance(exc, ValueError) else type(exc).__name__
            )
    for label, item in progress.get("captures", {}).items():
        try:
            rows = p12_report.export_ranks(cid, root, label, item)
            if rows is None:
                return dict(result, status="STOPPED")
            summary = window_summary(item, rows)
            measure.write(dest / (label + "-summary.json"), summary)
            if item.get("mode") == "full":
                # Shape/stack/memory evidence stays in the local per-rank files.
                # Do not mix instrumented timings with ops-only timing.
                summary = {
                    k: summary[k]
                    for k in ("status", "failed", "gaps", "shape", "target_rows", "kernel_rows")
                    if k in summary
                }
                baseline = result["windows"].get(label.removesuffix("_full"), {})
                summary["same_shape_as_ops"] = bool(
                    summary.get("shape") and summary["shape"] == baseline.get("shape")
                )
            result["windows"][label] = summary
        except p12_report.ERRORS as exc:
            result["windows"][label] = dict(status="REVIEW", gaps=[type(exc).__name__])
    if (
        progress.get("phase") == "done"
        and not result["issues"]
        and set(result["windows"]) == expected
        and all(x["status"] == "EXPORTED" for x in result["windows"].values())
    ):
        result["status"] = "EXPORTED"
    return result


def execute(work, args, identity, *, topic="p13", joint=None):
    """Use an isolated process group and graph capture for every arm."""
    folder = work / ("p15" if joint else topic)
    cid = identity[0]
    before, _ = host.idle(cid)
    host.check(before, "busy_or_ports_in_use")
    caps = probe(cid)
    measure.write(folder / "capabilities.json", caps)
    print("NATIVE_OPTIONS", caps)
    jobs = {}
    traces = dict(
        product=ap.PINS[topic],
        stage_order=measure.STAGES,
        metric_order_ms=p12_report.TIME_FIELDS + p12_report.WORK_FIELDS,
        rank_order=list(p12_report.RANKS),
        prefill_tokens=ap.PW_BUDGET,
        arms={},
        load_scope="untimed_eager",
        decode_load_requests=moe_run.DECODE_LOAD.requests if topic == "p15" else None,
    )
    arms = ("control", "candidate") if joint else ap.TOPICS[topic].arms
    for name in arms:
        if (work / "STOP").exists():
            return 3
        if topic == "p15":
            arm = ap.P15_ARMS[name]
            treatment, hccl = arm.treatment, arm.hccl
        else:
            treatment = joint["treatment"] if joint else name
            hccl = joint["hccl"] if name == "candidate" else DEFAULT
        args.hccl_mode, args.hccl_mib = hccl
        root = folder / name
        path = root / "run/rlt_tp8/job.json"
        job = json.loads(path.read_bytes())
        job.update(treatment=treatment, hccl=hccl, joint=bool(joint))
        print("ARM", name, treatment, "HCCL", *hccl, "PIN", job["sha"], flush=True)
        if treatment != "control" and not caps.get(treatment):
            jobs[name] = dict(job, status="SKIPPED", reason="native_capability_unverified")
            print("SKIP", name, "see capabilities.json")
            ablate.save(folder, jobs)
            continue
        measure.write(path, job)
        jobs[name] = ablate.run_session(args, identity, root, job)
        ablate.save(folder, jobs)
        if job["release"] != "PASS":
            return job["exit"] or 1
        if job["exit"]:
            # Unsupported optional native settings can be rejected before any
            # engine exists. Preserve failure details and allow the independent arm.
            if (
                not joint
                and treatment != "control"
                and job["exit"] == 1
                and not job.get("engine_loads")
                and job.get("phase") == "load"
                and job.get("error_type") in ("NotImplementedError", "ValueError", "TypeError")
            ):
                print("INIT_REVIEW", name, job["error_type"])
                continue
            return job["exit"]
        if joint:
            continue
        before, _ = host.idle(cid)
        host.check(before and host.container(args) == identity, "busy_or_changed")
        try:
            item = export(cid, root)
        except p12_report.ERRORS as exc:
            item = dict(status="REVIEW", gap=type(exc).__name__)
        finally:
            release, final = host.release(args, identity, before)
            print("POST_EXPORT_RELEASE=" + release, "HBM_MIB", final)
        item["release"] = release
        traces["arms"][name] = item
        measure.write(folder / "profile.json", traces)
        print("PROFILE_RESULT", name, item["status"])
        if release != "PASS" or item["status"] == "STOPPED":
            return 3 if item["status"] == "STOPPED" else 1
    loads = sum(j.get("engine_loads", 0) for j in jobs.values())
    feedback = json.loads((folder / "feedback.json").read_bytes())
    print("MEASUREMENTS=" + feedback["status"])
    if not joint:
        exported = sum(x["status"] == "EXPORTED" for x in traces["arms"].values())
        traces["status"] = "EXPORTED" if exported == len(arms) else "REVIEW"
        measure.write(folder / "profile.json", traces)
        print("PROFILES=" + traces["status"], f"ARMS={exported}/{len(arms)}")
        if topic == "p15":
            # Optional CANN tables must not change the benchmark or trace verdict.
            try:
                stats = moe_collectives.summarize(folder, traces)
                measure.write(folder / "collectives.json", stats)
                print("COLLECTIVES=" + str(folder / "collectives.json"))
            except p12_report.ERRORS as exc:
                print("COLLECTIVES_REVIEW", type(exc).__name__)
    print(folder.name.upper() + "_DONE", f"ENGINE_LOADS={loads}")
    return 0
