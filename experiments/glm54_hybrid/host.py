"""Run once on each host. Keep the P15/Phase 3 locks until local devices are released."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
import subprocess as sp
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

if "." in __name__:
    from .npu_inventory import idle_error, parse_inventory
else:
    from npu_inventory import idle_error, parse_inventory

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("/home/extra")
WORK = BASE / "glm54_work"
CONTAINER = "glm54"
PRODUCT_TREE = "8438987c651d30d770c35de4c72715c908bc8f5b"
PLUGINS = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,rlt"


def read(*args):
    return sp.check_output(args, text=True, timeout=120).strip()


def git(*args):
    return read("git", "-C", str(ROOT), *args)


def inside(path):
    return str(Path("/models") / path.relative_to(BASE))


def local_network(nodes):
    addresses = json.loads(read("ip", "-j", "-4", "addr", "show", "up"))
    matches = [
        (nodes.index(a["local"]), link["ifname"])
        for link in addresses
        for a in link["addr_info"]
        if a["local"] in nodes
    ]
    if len(matches) != 1 or nodes[0] == nodes[1]:
        raise RuntimeError("expected exactly one of the two distinct node IPs on this host")
    return matches[0]


def devices():
    inventory = parse_inventory(read("npu-smi", "info"), 0)
    used = [x for x, _ in inventory["hbm_mib_used_total"]]
    return used, idle_error(inventory)


def preflight(bundle=None):
    if bundle is None and git("rev-parse", "HEAD:vllm_rlt") != PRODUCT_TREE:
        raise RuntimeError("unexpected product tree")
    if bundle is None and git(
        "status", "--porcelain", "--", "vllm_rlt", "experiments/glm54_hybrid", "pyproject.toml"
    ):
        raise RuntimeError("modified product or launcher")
    (info,) = json.loads(read("docker", "inspect", CONTAINER))
    if not info["State"]["Running"] or info["HostConfig"]["NetworkMode"] != "host":
        raise RuntimeError("requires the running host-network glm54 container")
    if not any(
        m["Source"] == str(BASE) and m["Destination"] == "/models" and m["RW"]
        for m in info["Mounts"]
    ):
        raise RuntimeError("expected /home/extra mounted read-write at /models")
    for port in (8078, 18123, 18231, 18232, 18233):
        if read("ss", "-H", "-ltn", f"sport = :{port}"):
            raise RuntimeError(f"busy port {port}")
    before, error = devices()
    if error:
        raise RuntimeError(error)
    return info["Id"], info["Image"], before


def stage(folder, bundle):
    if bundle is None:
        return ROOT, git("rev-parse", "HEAD")
    source = folder / "source"
    with ZipFile(bundle) as archive:
        if archive.read("PRODUCT_TREE").decode() != PRODUCT_TREE:
            raise RuntimeError("unexpected product tree")
        archive.extractall(source)
    return source, hashlib.sha256(bundle.read_bytes()).hexdigest()


def run(nodes, mode, bundle=None):
    rank, iface = local_network(nodes)
    cid, image, before = preflight(bundle)
    folder = Path(tempfile.mkdtemp(prefix="p17.", dir=WORK))
    print(f"WORK={folder} NODE={rank} MODE={mode} HBM={before}", flush=True)
    root, revision = stage(folder, bundle)
    env = dict(
        VLLM_HOST_IP=nodes[rank],
        GLOO_SOCKET_IFNAME=iface,
        TP_SOCKET_IFNAME=iface,
        HCCL_IF_IP=nodes[rank],
        HCCL_SOCKET_IFNAME=iface,
        HCCL_BUFFSIZE="1024",
        HCCL_OP_EXPANSION_MODE="AIV",
        HCCL_CONNECT_TIMEOUT="1200",
        HCCL_EXEC_TIMEOUT="600",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1800",
        VLLM_ENGINE_READY_TIMEOUT_S="1800",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_PLUGINS=PLUGINS,
        VLLM_ENABLE_STARTUP_PLAN="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONFAULTHANDLER="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_PROC_BIND="false",
        OMP_NUM_THREADS="128",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        ASCEND_PROCESS_LOG_PATH=inside(folder / "ascend"),
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        PR3_IMAGE=image,
        PR3_SHA=revision,
    )
    cmd = ["docker", "exec", "-w", inside(folder)]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd += [
        cid,
        "python3",
        inside(root / "experiments/glm54_hybrid/node.py"),
        nodes[0],
        str(rank),
        mode,
    ]
    with (folder / "console.log").open("w") as log:
        child = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, start_new_session=True)
        start = time.monotonic()
        while True:
            try:
                rc = child.wait(timeout=30)
                break
            except KeyboardInterrupt:
                (folder / "STOP").touch()
                print("Stopping this run", flush=True)
            except sp.TimeoutExpired:
                progress = folder / "progress.json"
                phase = progress.read_text().strip() if progress.exists() else "rendezvous"
                print("P17_HEARTBEAT", round(time.monotonic() - start), phase, flush=True)
    deadline = time.monotonic() + 120
    while True:
        try:
            after, error = devices()
        except (OSError, sp.SubprocessError, ValueError):
            after, error = [], "inventory_unavailable"
        if not error or time.monotonic() >= deadline:
            break
        time.sleep(3)
    release = "FAIL" if error else "PASS"
    result = dict(
        node=rank,
        mode=mode,
        before=before,
        after=after,
        release=release,
        release_error=error,
        child_exit=rc,
        revision=revision,
        product_tree=PRODUCT_TREE,
    )
    for name in ("phase", "progress"):
        file = folder / f"{name}.json"
        if file.exists():
            result[name] = json.loads(file.read_bytes())
    (folder / "host.json").write_text(json.dumps(result) + "\n")
    code = rc or int(bool(error))
    print(f"RELEASE={release} HBM={after}")
    if mode == "smoke":
        feedback = folder / "feedback.json"
        data = json.loads(feedback.read_bytes()) if feedback.exists() else {}
        status = data.get("status", "INCOMPLETE")
        data.update(host=result, status=status)
        feedback.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        print("MEASUREMENTS=" + status, "TEARDOWN=" + ("PASS" if rc == 0 else "REVIEW"))
        if status != "COLLECTED":
            code = code or 2
        if code == 0:
            print(f"P17_DONE node={rank} SESSION_LOADS=1")
    (folder / "exit.code").write_text(f"{code}\n")
    return code


def main(bundle=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", nargs=2, type=ipaddress.IPv4Address)
    parser.add_argument("mode", choices=("link", "smoke"), default="smoke", nargs="?")
    args = parser.parse_args()
    os.umask(0o077)
    WORK.mkdir(exist_ok=True)
    with (WORK / ".glm54-315-phase3.lock").open("a") as lock:
        directory = os.open(WORK, os.O_RDONLY)
        try:
            for fd in (lock, directory):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(list(map(str, args.nodes)), args.mode, bundle)
        finally:
            os.close(directory)


def cli(bundle=None):
    try:
        status = main(bundle)
    except Exception as exc:
        print("BLOCKED", type(exc).__name__, str(exc))
        status = 1
    print(f"LAUNCHER_EXIT={status}")
    raise SystemExit(status)


if __name__ == "__main__":
    cli()
