"""Run once on each host. Keep the P15/Phase 3 locks until local devices are released."""

from __future__ import annotations

import argparse
import fcntl
import ipaddress
import json
import os
import subprocess as sp
import tempfile
import time
from pathlib import Path

# The Python 3.9 zipapp loader sets __package__ after module initialization.
if "." in __name__:
    from . import fabric
    from .npu_inventory import idle_error, parse_inventory
else:
    import fabric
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


def preflight(probe_only=False):
    if not probe_only and git("rev-parse", "HEAD:vllm_rlt") != PRODUCT_TREE:
        raise RuntimeError("unexpected product tree")
    if not probe_only and git(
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
    ports = (8078, 18123, 18231, 18232)
    for port in ports if probe_only else (*ports, 18233):
        if read("ss", "-H", "-ltn", f"sport = :{port}"):
            raise RuntimeError(f"busy port {port}")
    before, error = devices()
    if error:
        raise RuntimeError(error)
    return info["Id"], info["Image"], before


def run(nodes, mode):
    rank, iface = local_network(nodes)
    probe = mode == "p16"
    cid, image, before = preflight(probe)
    folder = Path(tempfile.mkdtemp(prefix="p16." if probe else "pr3.", dir=WORK))
    print(f"WORK={folder} NODE={rank} MODE={mode} HBM={before}", flush=True)
    revision = fabric.prepare(folder) if probe else git("rev-parse", "HEAD")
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
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_PLUGINS="ascend,ascend_kv_connector" if probe else PLUGINS,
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
        OMP_NUM_THREADS="1" if probe else "128",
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
        inside(folder / "node.py" if probe else Path(__file__).resolve().with_name("node.py")),
        nodes[0],
        str(rank),
        mode,
    ]
    with (folder / "console.log").open("w") as log:
        rc = sp.call(cmd, stdout=log, stderr=sp.STDOUT)
    deadline = time.monotonic() + 120
    after, error = devices()
    while error and time.monotonic() < deadline:
        time.sleep(3)
        after, error = devices()
    release = "FAIL" if error else "PASS"
    result = dict(
        node=rank,
        mode=mode,
        before=before,
        after=after,
        release=release,
        release_error=error,
        child_exit=rc,
    )
    code = rc or int(bool(error))
    (folder / "host.json").write_text(json.dumps(result) + "\n")
    if probe and not fabric.report(folder, result, revision):
        code = code or 2
    (folder / "exit.code").write_text(f"{code}\n")
    print(f"RELEASE={release} HBM={after}")
    if code == 0:
        print(
            f"P16_DONE ENGINE_LOADS=0 node={rank}" if probe else f"PR3_DONE mode={mode} node={rank}"
        )
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", nargs=2, type=ipaddress.IPv4Address)
    parser.add_argument("mode", choices=("link", "smoke", "p16"), default="smoke", nargs="?")
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.mode == "p16":
        WORK.mkdir(exist_ok=True)
    with (WORK / ".glm54-315-phase3.lock").open("a") as lock:
        directory = os.open(WORK, os.O_RDONLY)
        try:
            for fd in (lock, directory):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(list(map(str, args.nodes)), args.mode)
        finally:
            os.close(directory)


if __name__ == "__main__":
    try:
        status = main()
    except Exception as exc:
        print("BLOCKED", type(exc).__name__, str(exc))
        status = 1
    print(f"LAUNCHER_EXIT={status}")
    raise SystemExit(status)
