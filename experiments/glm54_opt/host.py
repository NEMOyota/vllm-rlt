"""Launch exactly one experiment in an existing idle eight-card container."""

from __future__ import annotations

import fcntl
import json
import re
import subprocess as sp
import time
from pathlib import Path

PLUGINS = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,rlt"
HEARTBEAT_SECONDS = 30
RELEASE_SECONDS = 120


def read(*cmd):
    return sp.check_output(cmd, text=True, timeout=120).strip()


def inventory(text: str):
    """Use the driver process table for idleness. HBM is evidence, not a magic cutoff."""
    parts = re.split(r"\bProcess\s+id\b", text, maxsplit=1, flags=re.IGNORECASE)
    devices = re.findall(r"\|\s*(\d+)\s+(9\d\d[A-Z]\d*)\s*\|\s*(\w+)", parts[0])
    ids = {int(index) for index, _, _ in devices}
    hbm = re.findall(r"[\s|](\d+)\s*/\s*(\d{5,6})\s*\|\s*$", parts[0], re.MULTILINE)
    seen = re.search(r"\|\s*\d+(?:\s+\d+)?\s*\|\s*\d+\s*\|", parts[-1])
    empty = re.findall(
        r"\bno running processes(?: found)?(?: in NPU\s+(\d+))?\.?\s*(?:\||$)",
        parts[-1],
        re.I | re.M,
    )
    idle = not seen and ("" in empty or (bool(empty) and set(map(int, empty)) == ids))
    healthy = (
        len(devices) == len(ids) == len(hbm) == 8
        and "HBM-Usage" in parts[0]
        and all(device == "910B3" and state == "OK" for _, device, state in devices)
        and all(0 <= int(u) <= int(t) for u, t in hbm)
    )
    return healthy and idle, [int(u) for u, _ in hbm]


def idle(cid):
    table = read("docker", "top", cid, "-eo", "pid,ppid,comm")
    pids = set(re.findall(r"^\s*(\d+)\s+", table, re.M))
    ports = [p for p in (8078, 18123) if read("ss", "-H", "-ltn", f"sport = :{p}")]
    clear, hbm = inventory(read("npu-smi", "info"))
    if ports or not clear or re.search("vllm|enginecore|apiserver", table, re.I):
        return set(), hbm
    return pids, hbm


def command(cid: str, work: Path, model: str | None):
    env = dict(
        VLLM_PLUGINS=PLUGINS,
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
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
        ASCEND_PROCESS_LOG_PATH=str(work / "ascend"),
    )
    if model:
        env["MODEL_DIR"] = model
    cmd = ["docker", "exec", "-w", str(work)]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    return [*cmd, cid, "python3", "-m", "glm54_opt.npu"]


def _heartbeat(out):
    try:
        phase = json.loads((out / "progress.json").read_text())["phase"]
    except (OSError, KeyError, ValueError):
        phase = "bootstrap"
    try:
        _, hbm = inventory(read("npu-smi", "info"))
    except (OSError, sp.SubprocessError):
        hbm = []
    return {"phase": phase, "hbm_mib": hbm}


def launch(args, out: Path):
    host, guest = args.mount
    host = host.resolve()
    guest_work = guest / out.relative_to(host)
    (info,) = json.loads(read("docker", "inspect", args.container))
    mounts = {(m["Source"], m["Destination"], m["RW"]) for m in info["Mounts"]}
    if (
        not info["State"]["Running"]
        or info["State"]["Paused"]
        or (str(host), str(guest), True) not in mounts
    ):
        raise SystemExit("BLOCKED existing container and writable shared mount required")
    cid = info["Id"]
    # One host lock across all topics, no changes to the container lifecycle.
    with (host / ".glm54-opt.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before, hbm = idle(cid)
        if not before:
            raise SystemExit("BLOCKED verify eight healthy idle NPUs, process table and ports")
        start = time.monotonic()
        report = {"image_config": info["Image"], "before_mib": hbm}
        print("START", args.topic, "HBM", hbm, flush=True)
        with (out / "engine.log").open("w") as log, (out / "heartbeat.jsonl").open("w") as beat:
            proc = sp.Popen(command(cid, guest_work, args.model), stdout=log, stderr=sp.STDOUT)
            while True:
                try:
                    report["exit"] = proc.wait(timeout=HEARTBEAT_SECONDS)
                    break
                except sp.TimeoutExpired:
                    row = dict(_heartbeat(out), elapsed_s=round(time.monotonic() - start, 1))
                    print(json.dumps(row), file=beat, flush=True)
                    print("HEARTBEAT", row, flush=True)
        deadline = time.monotonic() + RELEASE_SECONDS
        while True:
            after, hbm = idle(cid)
            if (after and after <= before) or time.monotonic() >= deadline:
                break
            time.sleep(3)
        release = "PASS" if after and after <= before else "CHECK"
        report.update(after_mib=hbm, release=release, elapsed_s=round(time.monotonic() - start, 1))
        (out / "host.json").write_text(json.dumps(report, indent=2) + "\n")
        feedback = out / "feedback.json"
        if feedback.exists():
            print("FEEDBACK", feedback, flush=True)
        print("RELEASE", release, "EXIT", report["exit"], "HBM", hbm, flush=True)
        return report["exit"] or int(release != "PASS" or not feedback.exists())
