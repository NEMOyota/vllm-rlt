"""Separate engines per native MoE configuration. Export after release."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import ablate, host, measure, moe_report, p12_report, v3_memory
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


def export(cid, root):
    folder = root / "run/rlt_tp8"
    progress = host.progress(folder / "profile")
    result = dict(status="REVIEW", windows={}, profile_hbm=v3_memory.profile_hbm(folder))
    if progress.get("load_valid"):
        try:
            rows = json.loads((folder / "profile/load.json").read_bytes())
            result["prefill_assignments"] = moe_report.loads(rows, ap.PW_BUDGET)
        except p12_report.ERRORS as exc:
            result["load_gap"] = (
                str(exc)[:80] if isinstance(exc, ValueError) else type(exc).__name__
            )
    for label, item in progress.get("captures", {}).items():
        rows = p12_report.export_ranks(cid, root, label, item)
        if rows is None:
            return dict(result, status="STOPPED")
        summary = p12_report.summarize(item, rows)
        for key in ("mega_named_rows", "gmm_union_ms", "gmm_collective_overlap_ms"):
            summary[key] = [rows.get(i, {}).get("kernels", {}).get(key) for i in p12_report.RANKS]
        if rows.get(0):
            stages = [s for s in rows[0]["stages"] if s["target"]]
            summary["target_rows"] = [len(s["spans"]) for s in stages]
            summary["target_route"] = [s["route"] for s in stages]
        result["windows"][label] = summary
    if (
        progress.get("phase") == "done"
        and result.get("prefill_assignments")
        and set(result["windows"]) == {"prefill", "decode"}
        and all(x["status"] == "EXPORTED" for x in result["windows"].values())
    ):
        result["status"] = "EXPORTED"
    return result


def execute(work, args, identity, *, joint=None):
    """P15 reuses the selected treatment and changes only the HCCL settings."""
    folder = work / ("p15" if joint else "p13")
    cid = identity[0]
    before, _ = host.idle(cid)
    host.check(before, "busy_or_ports_in_use")
    caps = probe(cid)
    measure.write(folder / "capabilities.json", caps)
    print("NATIVE_OPTIONS", caps)
    jobs = {}
    traces = dict(
        product=ap.P13_PIN,
        stage_order=measure.STAGES,
        metric_order_ms=p12_report.TIME_FIELDS + p12_report.WORK_FIELDS,
        rank_order=list(p12_report.RANKS),
        prefill_tokens=ap.PW_BUDGET,
        arms={},
    )
    arms = ("control", "candidate") if joint else ap.TOPICS["p13"].arms
    for name in arms:
        if (work / "STOP").exists():
            return 3
        treatment = joint["treatment"] if joint else name
        hccl = joint["hccl"] if name == "candidate" else DEFAULT
        args.hccl_mode, args.hccl_mib = hccl
        root = folder / name
        path = root / "run/rlt_tp8/job.json"
        job = json.loads(path.read_bytes())
        job.update(treatment=treatment, hccl=hccl, joint=bool(joint))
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
    print("P15_DONE" if joint else "P13_DONE", f"ENGINE_LOADS={loads}")
    return 0
