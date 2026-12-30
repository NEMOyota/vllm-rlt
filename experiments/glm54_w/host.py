"""Run the RLT arm of the full W matrix in an idle Ascend container."""

from __future__ import annotations

import json
import re
import subprocess as sp
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.glm54_w import npu_inventory, report
from experiments.glm54_w.check_sharegpt import read_sharegpt
from experiments.glm54_w.plan import CORPUS_SIZE, DIGEST, PLANS

ROOT = Path(__file__).resolve().parents[3] / "repo"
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


def command(args, cid, arm, *, root=ROOT):
    host, mount = args.mount
    repo = mount / root.relative_to(host)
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
        HCCL_BUFFSIZE=str(getattr(args, "hccl_mib", 1024)),
        HCCL_OP_EXPANSION_MODE=getattr(args, "hccl_mode", "AIV"),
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
    return [*cmd, "python3", str(repo.parent / "tools/experiments/glm54_w/bootstrap.py")]


def progress(folder):
    p = folder / "progress.json"
    return json.loads(p.read_bytes()) if p.exists() else {"phase": "bootstrap"}


def supervise(cmd, folder, *, sample_s=SAMPLE_S):
    start = time.monotonic()
    peak = []
    with (
        (folder / "engine.log").open("x") as out,
        sp.Popen(cmd, stdout=out, stderr=sp.STDOUT) as child,
    ):
        while child.poll() is None:
            try:
                child.wait(timeout=sample_s)
            except sp.TimeoutExpired:
                try:
                    used, _ = devices()
                    profiling = (folder / "benchmark.json").is_file()
                    if len(used) == 8 and not profiling:
                        peak = [max(x, y) for x, y in zip(peak or used, used)]
                    entry = dict(
                        arm=folder.name,
                        profiling=profiling,
                        elapsed_s=round(time.monotonic() - start),
                        phase=progress(folder / "profile" if profiling else folder)["phase"],
                        hbm_mib=used,
                    )
                    print("HEARTBEAT", entry, flush=True)
                    with (folder / "heartbeat.jsonl").open("a") as log:
                        print(json.dumps(entry), file=log)
                except (OSError, sp.SubprocessError, ValueError, KeyError, TypeError) as exc:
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


def check_corpus(path, mount):
    path = path.resolve(strict=True)
    check(mount in path.parents, "sharegpt_mount")
    check(len(read_sharegpt(path, DIGEST)) == CORPUS_SIZE, "sharegpt_rows")
    return path


def run_arm(args, identity, arm, *, root=ROOT):
    from .v3_memory import SAMPLE_S as memory_sample_s

    check(arm == "rlt_tp8" and args.plan == "full", "rlt_only")
    cid = identity[0]
    folder = root.parent / "run" / arm
    before, hbm = idle(cid)
    check(before and container(args) == identity, "busy_or_changed")
    folder.mkdir(mode=0o700)
    (folder / "ascend").mkdir()
    print("ARM=" + arm, flush=True)
    try:
        rc, peak = supervise(command(args, cid, arm, root=root), folder, sample_s=memory_sample_s)
    finally:
        status, final = release(args, identity, before)
        print("RELEASE=" + status, flush=True)
    checkpoint = folder / "benchmark.json"
    result = json.loads(checkpoint.read_bytes()) if checkpoint.is_file() else progress(folder)
    result.update(
        exit=rc, release=status, before_mib=hbm, after_mib=final, sampled_peak_mib=peak or None
    )
    if not checkpoint.is_file() and rc == 3 and status == "PASS":
        result["status"] = "STOPPED"
    elif not (
        checkpoint.is_file()
        and result.get("plan") == args.plan
        and result.get("arm") == arm
        and result.get("engine_loads") == 1
        and result.get("status") == "PASS"
        and result.get("phase") == "done"
        and set(result.get("cases", {})) == {c.key for c in PLANS[args.plan][0]}
        and status == "PASS"
    ):
        result["status"] = "FAIL"
    return result


def save(summary, run=RUN):
    (run / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    try:
        text = report.render(summary)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
        print("FEEDBACK_REVIEW", type(exc).__name__, flush=True)
        text = "Summary retained locally in summary.json. Review Markdown export.\n"
    if len(text.encode()) >= FEEDBACK_LIMIT:
        # Only the cross-network handoff is bounded. Keep the entire report locally.
        (run / "feedback.full.md").write_text(text)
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
    (run / "feedback.md").write_text(text)
