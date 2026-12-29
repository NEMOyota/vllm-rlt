"""Offline diagnostic launcher. Operates in a new private directory on the same mount."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import host, measure, plan
from experiments.glm54_w.host import RUN, WORK, check
from experiments.glm54_w.profile_groups import history
from experiments.glm54_w.profile_run import RESERVE_GIB, SERIAL
from experiments.glm54_w.profile_worker import MODES

IMAGE = "sha256:610e840d68693813e7fd84a4950b39006e6a722c11c00a2ba02c0ae428188bff"
PIN = "ff603f6c2123d5387f6e14b6010ab8d30f72731d"
MOUNT = (Path("/home/extra"), Path("/models"))


def inside(path):
    return MOUNT[1] / path.relative_to(MOUNT[0])


def helper(cid, folder, module, *args):
    return [
        "docker",
        "exec",
        "-w",
        str(inside(folder.parents[1] / "tools")),
        "-e",
        f"W_RUN={inside(folder)}",
        "-e",
        "ASCEND_RT_VISIBLE_DEVICES=0",
        "-e",
        f"ASCEND_PROCESS_LOG_PATH={inside(folder / 'ascend')}",
        "-e",
        "HF_HUB_OFFLINE=1",
        cid,
        "python3",
        "-B",
        "-u",
        "-m",
        f"experiments.glm54_w.{module}",
        *args,
    ]


def export_one(cid, folder, label):
    log = folder / (label + ".export.log")
    cmd = helper(cid, folder, "profile_report", str(inside(folder / "traces" / label)))
    with log.open("x") as dst:
        rc = subprocess.run(cmd, stdout=dst, stderr=subprocess.STDOUT, check=False).returncode
    with log.open(errors="replace") as src:
        for line in src:
            if rc == 0 and line.startswith("EXPORT_JSON="):
                return json.loads(line.split("=", 1)[1])
    return {"status": "REVIEW", "export_exit": rc, "gaps": ["inspect_export_log"]}


def prepare(args):
    check(args.mount[0] in args.sharegpt.parents, "sharegpt_mount")
    check(len(host.read_sharegpt(args.sharegpt, plan.DIGEST)) == plan.CORPUS_SIZE, "sharegpt")
    old = json.loads((args.previous / "run/summary.json").read_bytes())
    check(old["product_sha"] == PIN, "reference_sha")
    fingerprint = old["jobs"]["rlt_tp8"]["corpus"]["inputs_sha256"]
    measure.write(RUN / "reference.json", fingerprint)


def save(summary):
    measure.write(RUN / "summary.json", summary)
    # No logs, model prompts, trace contents, paths or stack strings are included.
    text = json.dumps(summary, ensure_ascii=True, separators=(",", ":"))
    if len(text) > 28_000:
        text = json.dumps({"status": summary["status"], "detail": "review_local_summary"})
    (RUN / "feedback.txt").write_text(text + "\n")


def execute(mode):
    check(mode in ("probe", "pair"), "unknown_plan")
    check(WORK.stat().st_mode & 0o077 == 0 and not RUN.exists(), "private_fresh_work")
    args = SimpleNamespace(
        plan="profile",
        image=IMAGE,
        container="glm54",
        mount=MOUNT,
        model=Path("/models/GLM-5.4-Flash"),
        previous=Path(os.environ["PROFILE_REFERENCE"]),
        sharegpt=Path(os.environ["RLT_SHAREGPT_PATH"]).resolve(),
    )
    identity = host.container(args)
    cid = identity[0]
    RUN.mkdir(mode=0o700)
    if mode == "pair":
        prepare(args)
    arms = ("probe",) if mode == "probe" else plan.ARMS
    summary = dict(
        mode=mode,
        product=PIN if mode == "pair" else None,
        profile_rank=0,
        status="RUNNING",
        jobs={},
        warnings=[],
    )
    if mode == "probe":
        summary["history_pair_ms_p50_p95"] = history(args.previous)
    save(summary)
    for arm in arms:
        if (WORK / "STOP").exists():
            summary["status"] = "STOPPED"
            break
        check(shutil.disk_usage(WORK).free >= RESERVE_GIB * 2**30, "low_space")
        before, hbm = host.idle(cid)
        check(before and host.container(args) == identity, "busy_or_changed")
        folder = RUN / arm
        folder.mkdir(mode=0o700)
        (folder / "ascend").mkdir()
        print("ARM=" + arm, flush=True)
        job = summary["jobs"][arm] = dict(before_mib=hbm, exports={})
        cmd = (
            helper(cid, folder, "profile_worker")
            if arm == "probe"
            else host.command(args, cid, arm)
        )
        start = time.monotonic()
        try:
            rc, peak = host.supervise(cmd, folder)
            job.update(exit=rc, peak_mib=peak, run_s=round(time.monotonic() - start, 2))
        finally:
            release, final = host.release(args, identity, before)
            job.update(release=release, after_mib=final)
            print("RELEASE=" + release, flush=True)
            save(summary)
        if release != "PASS":
            summary["status"] = "CHECK_RELEASE"
            break
        if rc == 3 or (WORK / "STOP").exists():
            summary["status"] = "STOPPED"
            break
        if rc != 0:
            summary["status"] = "ENGINE_FAILED"
            break
        if arm == "probe":
            names = ["probe"]
        else:
            job["run"] = state = host.progress(folder)
            names = [case.name for case in SERIAL]
            if state.get("warnings") or state.get("status") != "FINISHED":
                summary["warnings"].append(arm + "_progress")
        for name in names:
            for kind in MODES:
                if (WORK / "STOP").exists():
                    summary["status"] = "STOPPED"
                    save(summary)
                    return 3
                label = name + "_" + kind
                print("EXPORT", arm, label, flush=True)
                try:
                    if shutil.disk_usage(WORK).free < RESERVE_GIB * 2**30:
                        result = {"status": "REVIEW", "gaps": ["low_space"]}
                    else:
                        result = export_one(cid, folder, label)
                except (OSError, ValueError, subprocess.SubprocessError) as e:
                    result = {"status": "REVIEW", "gaps": [type(e).__name__]}
                job["exports"][label] = result
                if result["status"] != "EXPORTED":
                    summary["warnings"].append(arm + "_" + label)
                save(summary)
        release, final = host.release(args, identity, before)
        job.update(post_export_release=release, after_export_mib=final)
        print("POST_EXPORT_RELEASE=" + release, flush=True)
        if release != "PASS":
            summary["status"] = "CHECK_RELEASE"
            break
    else:
        if mode == "pair":
            a, b = (summary["jobs"][arm]["run"] for arm in arms)
            for field in ("inputs_sha256", "runtime"):
                if not a.get(field) or a[field] != b.get(field):
                    summary["warnings"].append("different_" + field)
        summary["status"] = "REVIEW" if summary["warnings"] else "EXPORTED"
    save(summary)
    print("PROFILE_RESULT=" + summary["status"], flush=True)
    return {"EXPORTED": 0, "REVIEW": 2, "STOPPED": 3}.get(summary["status"], 1)


if __name__ == "__main__":
    os.umask(0o077)
    lock = os.open(WORK.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(execute(sys.argv[1]))
    finally:
        os.close(lock)
