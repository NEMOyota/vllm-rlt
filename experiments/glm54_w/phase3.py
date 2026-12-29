"""Full optimized TP8 W run followed by one profiling suite on the same engine."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import ablate, historical, host, measure, plan, profile_host, v3_memory
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w.profile_host import IMAGE, MOUNT
from experiments.glm54_w.profile_run import RESERVE_GIB, SERIAL
from experiments.glm54_w.profile_worker import MODES

ARM = "rlt_tp8"
BASE = MOUNT[0] / "glm54_work"


def source_digest(root):
    """Fingerprint the imported product, ignoring generated runtime state."""
    h = hashlib.sha256()
    for path in [root / "pyproject.toml", *sorted((root / "vllm_rlt").rglob("*.py"))]:
        h.update(str(path.relative_to(root)).encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def prepare(work):
    pin = ap.PREFILL_PIN
    host.check(not ablate.git("status", "--porcelain", "--", "experiments"), "harness_changed")
    ablate.fetch_products([pin])
    ablate.materialize(work, pin)
    manifest = dict(
        harness=ablate.git("rev-parse", "HEAD"),
        product=pin,
        tree=ablate.git("rev-parse", pin + "^{tree}"),
        source_sha256=source_digest(work / "repo"),
        options=ap.phase3_options(),
        corpus_sha256=plan.DIGEST,
        cases=[c.key for c in plan.REQUIRED],
        waves=plan.PLANS["full"][1],
        warmup_requests=plan.WARMUPS,
    )
    measure.write(work / "manifest.json", manifest)
    print("PRODUCT_SHA=" + pin, "HARNESS_SHA=" + manifest["harness"])
    return manifest


def compare(work):
    try:
        return historical.build(work)
    except historical.DATA_ERRORS as exc:
        print("THREE_WAY=REVIEW", type(exc).__name__, str(exc)[:160])
        return False


def check_history():
    """Report archive gaps early. Only the standalone check uses this as an exit code."""
    try:
        jobs, _ = historical.load_references(BASE)
        if len(jobs) != len(historical.REFERENCES):
            return False
        table = historical.compare(jobs)["pr315_vs_native"]
        print("HISTORICAL", table.get("counts", table["status"]))
        return table["status"] == "COMPARED"
    except historical.DATA_ERRORS as exc:
        print("HISTORICAL_REVIEW", type(exc).__name__)
        return False


def profile_exports(work, args, identity, job):
    """Analyse traces after workers exit. Do not start another model."""
    run = work / "run"
    folder = run / ARM
    output = run / "profile.json"
    state = host.progress(folder / "profile")
    result = dict(
        status="REVIEW",
        profile_rank=0,
        hbm=v3_memory.profile_hbm(folder),
        product=ap.PREFILL_PIN,
        run=state,
        process_exit=job["exit"],
        exports={},
        warnings=list(state.get("warnings", [])),
    )
    warnings = result["warnings"]
    if state.get("status") != "FINISHED" or job["exit"]:
        warnings.append("profile_incomplete")
    if state.get("inputs_sha256") != job["corpus"]["inputs_sha256"]:
        warnings.append("profile_inputs")
    runtime = state.get("runtime", {})
    if any(runtime.get(k) != v for k, v in {**job["runtime"], **job["kv"]}.items()):
        warnings.append("profile_runtime")
    measure.write(output, result)
    before, _ = host.idle(identity[0])
    if not before or host.container(args) != identity:
        warnings.append("busy_or_container_changed")
        measure.write(output, result)
        return "REVIEW"
    try:
        for case in SERIAL:
            for mode in MODES:
                if (work / "STOP").exists():
                    result["status"] = "STOPPED"
                    return "STOPPED"
                label = f"{case.name}_{mode}"
                print("EXPORT", label)
                try:
                    if not (folder / "traces" / label).is_dir():
                        entry = dict(status="REVIEW", gaps=["missing_capture"])
                    elif shutil.disk_usage(work).free < RESERVE_GIB * 2**30:
                        entry = dict(status="REVIEW", gaps=["low_space"])
                    else:
                        entry = profile_host.export_one(identity[0], folder, label)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    entry = dict(status="REVIEW", gaps=[type(exc).__name__])
                result["exports"][label] = entry
                if entry.get("status") != "EXPORTED" or label not in state.get("captures", {}):
                    warnings.append(label)
                measure.write(output, result)
    finally:
        release, final = host.release(args, identity, before)
        result.update(post_export_release=release, after_mib=final)
        print("POST_EXPORT_RELEASE=" + release)
        measure.write(output, result)
    result["status"] = (
        "CHECK_RELEASE" if release != "PASS" else "REVIEW" if warnings else "EXPORTED"
    )
    measure.write(output, result)
    return result["status"]


def run(work, corpus):
    host.check(work.parent == BASE and not work.stat().st_mode & 0o077, "private_workdir")
    args = SimpleNamespace(
        plan="full",
        container="glm54",
        image=IMAGE,
        mount=MOUNT,
        model=Path("/models/GLM-5.4-Flash"),
        sharegpt=corpus,
    )
    manifest = prepare(work)
    identity = host.container(args)
    dest = work / "run"
    dest.mkdir(mode=0o700)
    if (work / "STOP").exists():
        return 3
    job = host.run_arm(args, identity, ARM, root=work / "repo")
    try:
        job["hbm"] = v3_memory.summarize(dest / ARM, job, layouts=ap.phase3_layouts())
    except historical.DATA_ERRORS as exc:
        job["hbm"] = dict(status="REVIEW", error=type(exc).__name__)
    print("HBM", json.dumps(job["hbm"]))
    status = "COLLECTED" if job["status"] == "PASS" else job["status"]
    summary = dict(
        plan="full",
        scope="optimized_only",
        product_sha=manifest["product"],
        harness=manifest["harness"],
        status=status,
        jobs={ARM: job},
    )
    try:
        summary["source_unchanged"] = source_digest(work / "repo") == manifest["source_sha256"]
    except OSError:
        summary["source_unchanged"] = False
    host.save(summary, dest)
    code = {"COLLECTED": 0, "STOPPED": 3}.get(status, 1)
    print(f"PLAN=full RESULT={status} ROUND_EXIT={code} ENGINE_LOADS={job.get('engine_loads', 0)}")
    if code:
        return code

    # Independent postprocessing. An archive gap never cancels analysis of a new trace.
    compare(work)
    if job["exit"] == 3 or (work / "STOP").exists():
        return 3
    try:
        profile = profile_exports(work, args, identity, job)
    except (*historical.DATA_ERRORS, subprocess.SubprocessError) as exc:
        print("EXPORT_REVIEW", type(exc).__name__)
        profile = "REVIEW"
    print("PROFILE_RESULT=" + profile)
    if profile == "STOPPED":
        return 3
    if job["exit"] or profile == "CHECK_RELEASE" or not summary["source_unchanged"]:
        return 1
    return 0 if profile == "EXPORTED" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "report", "run"))
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "report":
        if not args.work:
            parser.error("report requires --work")
        return 0 if compare(args.work.resolve()) else 2

    corpus = host.check_corpus(
        Path(os.environ.get("RLT_SHAREGPT_PATH", BASE / "data/sharegpt-seed0.json")), MOUNT[0]
    )
    print(
        "ONLY_ARM=rlt_tp8 KV=auto UTILIZATION="
        + str(ap.phase3_options()["gpu_memory_utilization"]),
        "PREFILL",
        ap.phase3_layouts(),
    )
    ok = check_history()
    print("CHECK=" + ("PASS" if ok else "REVIEW"))
    if args.action == "check":
        return 0 if ok else 2
    if not args.work:
        parser.error("run requires --work")
    lock = os.open(BASE, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args.work.resolve(), corpus)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
