"""Run a single phase on an idle, pre-existing Ascend container."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess as sp
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import npu_inventory, report
from experiments.glm54_w.check_sharegpt import read_sharegpt
from experiments.glm54_w.plan import ARMS, CORPUS_SIZE, DIGEST, PLANS

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
RUN = WORK / "run"
FEEDBACK_LIMIT = 28_000
COMMON = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling"
SAMPLE_S = 15
RELEASE_S = 120


def read(*args):
    return sp.check_output(args, timeout=120, text=True).strip()


def check(ok, reason):
    if not ok:
        raise SystemExit("BLOCKED " + reason)


def container(args):
    (info,) = json.loads(read("docker", "inspect", args.container))
    state = info["State"]
    check(state["Running"] and not state["Paused"], "container_state")
    check(info["Image"] == args.image, "image_config_id")
    mounts = {(m["Source"], m["Destination"], m["RW"]) for m in info["Mounts"]}
    check((*map(str, args.mount), True) in mounts, "mount")
    return info["Id"], state["StartedAt"]


def devices():
    data = npu_inventory.parse_inventory(read("npu-smi", "info"), 0)
    return [x for x, _ in data["hbm_mib_used_total"]], npu_inventory.idle_error(data)


def idle(cid):
    table = read("docker", "top", cid, "-eo", "pid,ppid,comm")
    pids = set(re.findall(r"^\s*(\d+)\s+", table, re.M))
    ports = [p for p in (8078, 18123) if read("ss", "-H", "-ltn", f"sport = :{p}")]
    hbm, error = devices()
    busy = bool(re.search("vllm|enginecore|apiserver", table, re.I))
    print("CHECK", dict(hbm=hbm, ports=ports, engine=busy, error=error), flush=True)
    return (set() if ports or busy or error else pids), hbm


def command(args, cid, arm):
    host, mount = args.mount
    repo = mount / ROOT.relative_to(host)
    dest = repo.parent / "run" / arm
    env = dict(
        MODEL_DIR=str(args.model),
        W_PLAN=args.plan,
        W_ARM=arm,
        W_RUN=str(dest),
        VLLM_PLUGINS=COMMON + (",rlt" if arm == "rlt_tp8" else ",ascend_model"),
        VLLM_ENABLE_V1_MULTIPROCESSING="0" if args.plan == "functional" else "1",
        VLLM_ENABLE_STARTUP_PLAN="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        OMP_PROC_BIND="false",
        OMP_NUM_THREADS="128",
        HCCL_BUFFSIZE="1024",
        HCCL_OP_EXPANSION_MODE="AIV",
        HCCL_EXEC_TIMEOUT="3600",
        HCCL_CONNECT_TIMEOUT="1200",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="3000",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        PYTHONFAULTHANDLER="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        ASCEND_PROCESS_LOG_PATH=str(dest / "ascend"),
    )
    if args.plan != "functional":
        env["RLT_SHAREGPT_PATH"] = str(mount / args.sharegpt.relative_to(host))
    cmd = ["docker", "exec", "-w", str(repo)]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.append(cid)
    if args.plan == "functional":
        cmd.extend(["timeout", "--kill-after=30s", "3600s"])
    return [*cmd, "python3", "experiments/glm54_w/bootstrap.py"]


def progress(folder):
    p = folder / "progress.json"
    return json.loads(p.read_bytes()) if p.exists() else {"phase": "bootstrap"}


def supervise(cmd, folder):
    start = time.monotonic()
    peak = []
    with (
        (folder / "engine.log").open("x") as out,
        sp.Popen(cmd, stdout=out, stderr=sp.STDOUT) as child,
    ):
        while child.poll() is None:
            try:
                child.wait(timeout=SAMPLE_S)
            except sp.TimeoutExpired:
                try:
                    used, _ = devices()
                    if len(used) == 8:
                        peak = [max(x, y) for x, y in zip(peak or used, used)]
                    entry = dict(
                        arm=folder.name,
                        elapsed_s=round(time.monotonic() - start),
                        phase=progress(folder)["phase"],
                        hbm_mib=used,
                    )
                    print("HEARTBEAT", entry, flush=True)
                    with (folder / "heartbeat.jsonl").open("a") as log:
                        print(json.dumps(entry), file=log)
                except (OSError, sp.SubprocessError, ValueError) as exc:
                    print("SAMPLE_UNAVAILABLE", type(exc).__name__, flush=True)
    return child.returncode, peak


def release(args, identity, before):
    end = time.monotonic() + RELEASE_S
    final = None
    while True:
        try:
            after, final = idle(identity[0])
            if after and not (after - before) and container(args) == identity:
                return "PASS", final
        except (OSError, sp.SubprocessError, ValueError) as exc:
            print("RELEASE_SAMPLE_UNAVAILABLE", type(exc).__name__, flush=True)
        if time.monotonic() >= end:
            return "CHECK_LOCALLY", final
        time.sleep(5)


def run_arm(args, identity, arm):
    cid = identity[0]
    folder = RUN / arm
    before, hbm = idle(cid)
    check(before and container(args) == identity, "busy_or_changed")
    folder.mkdir(mode=0o700)
    (folder / "ascend").mkdir()
    print("ARM=" + arm, flush=True)
    try:
        rc, peak = supervise(command(args, cid, arm), folder)
    finally:
        status, final = release(args, identity, before)
        print("RELEASE=" + status, flush=True)
    result = progress(folder)
    result.update(
        exit=rc, release=status, before_mib=hbm, after_mib=final, sampled_peak_mib=peak or None
    )
    valid = result.get("plan") == args.plan and result.get("arm") == arm and status == "PASS"
    pair = (rc, result.get("status"))
    if valid and pair == (3, "STOPPED"):
        return result
    valid = valid and result["phase"] == "done"
    if args.plan == "functional":
        valid = (
            valid
            and pair in ((0, "PASS"), (2, "REVIEW"))
            and result.get("structure") == "PASS"
            and result.get("consistency") == pair[1]
        )
    else:
        valid = (
            valid
            and pair == (0, "PASS")
            and set(result.get("cases", {})) == {c.key for c in PLANS[args.plan][0]}
        )
    if not valid:
        result["status"] = "FAIL"
    return result


def save(summary):
    (RUN / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    if summary["plan"] == "functional":
        text = (
            "# TP8 functional validation\n\n```json\n" + json.dumps(summary, indent=2) + "\n```\n"
        )
    else:
        text = report.render(summary)
    if len(text.encode()) >= FEEDBACK_LIMIT:
        # Only the cross-network handoff is bounded. Keep the entire report locally.
        (RUN / "feedback.full.md").write_text(text)
        print("FEEDBACK_COMPACT", flush=True)
        text = (
            f"# {summary['plan']} / {summary['status']}\n"
            f"product_sha={summary['product_sha']}\n"
            "Full report retained locally in feedback.full.md and summary.json.\n"
        )
        for arm, job in summary["jobs"].items():
            text += (
                f"{arm} status={job['status']} release={job['release']} "
                f"cases={len(job.get('cases', {}))}\n"
            )
    (RUN / "feedback.md").write_text(text)


def execute(args):
    check(ROOT.name == "repo" and not WORK.stat().st_mode & 0o077, "private_workdir")
    sha = read("git", "-C", str(ROOT), "rev-parse", "HEAD")
    check(
        sha == args.commit and not read("git", "-C", str(ROOT), "status", "--porcelain"), "checkout"
    )
    check(not RUN.exists(), "already_run")
    functional = args.plan == "functional"
    if not functional:
        check(args.sharegpt is not None, "missing_sharegpt")
        args.sharegpt = args.sharegpt.resolve(strict=True)
        check(args.mount[0] in args.sharegpt.parents, "sharegpt_mount")
        check(len(read_sharegpt(args.sharegpt, DIGEST)) == CORPUS_SIZE, "sharegpt_rows")
    identity = container(args)
    RUN.mkdir(mode=0o700)
    print("HOST_SHA=" + sha, flush=True)
    summary = dict(plan=args.plan, product_sha=sha, harness="glm54_w", status="RUNNING", jobs={})
    for arm in ("rlt_tp8",) if functional else ARMS:
        if (WORK / "STOP").is_file():
            summary["status"] = "STOPPED"
            break
        result = run_arm(args, identity, arm)
        summary["jobs"][arm] = result
        save(summary)
        if result["status"] != "PASS":
            summary["status"] = result["status"]
            break
    else:
        if functional:
            summary["status"] = "PASS"
        else:
            summary["comparison"] = report.compare(args.plan, summary["jobs"])
            summary["status"] = "COLLECTED" if summary["comparison"] else "FAIL"
    save(summary)
    code = {"PASS": 0, "COLLECTED": 0, "REVIEW": 2, "STOPPED": 3}.get(summary["status"], 1)
    print(f"PLAN={args.plan} RESULT={summary['status']} ROUND_EXIT={code}")
    print("HOST_FEEDBACK=" + str(RUN / "feedback.md"))
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", choices=("functional", *PLANS))
    parser.add_argument("--exclusive", action="store_true", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--mount", type=Path, nargs=2, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sharegpt", type=Path)
    parser.add_argument("--commit", required=True)
    os.umask(0o077)
    fd = os.open(WORK.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(execute(parser.parse_args()))
    finally:
        os.close(fd)
