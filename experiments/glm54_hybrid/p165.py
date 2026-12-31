"""Two-host Ascend communication timings, no model files or inference service."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.resources
import ipaddress
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if "." in __name__:
    from . import fabric, host
    from .p165_bench import HIDDEN, LOCAL, plan, save
else:
    import fabric
    import host
    from p165_bench import HIDDEN, LOCAL, plan, save


def prefix(value):
    """An address label only. Do not infer a network mask or a gateway."""
    return str(ipaddress.IPv4Address(value + ".0")).rsplit(".", 1)[0]


def npu_addresses(expected):
    def query(index):
        rc, text = fabric.query(fabric.TOOL, "-i", str(index), "-ip", "-g")
        if rc:
            return None
        ip = fabric.field(text, r"(?:device\s+)?ip(?:v4)?[\s_]*(?:addr(?:ess)?)?|address")
        return fabric.address(ip.split()[0].split("/")[0]) if ip else None

    with ThreadPoolExecutor(max_workers=LOCAL) as pool:
        addresses = list(filter(None, pool.map(query, range(LOCAL))))
    count = len(set(addresses))
    matches = sum(a.startswith(expected + ".") for a in addresses) if expected else None
    good = count == LOCAL and matches in (None, LOCAL)
    return dict(
        status="PASS" if good else "REVIEW",
        unique=count,
        matched=matches,
        missing=LOCAL - len(addresses),
    )


def prepare(folder):
    files = importlib.resources.files(__package__) if __package__ else Path(__file__).parent
    digest = hashlib.sha256()
    for name in (
        "p165.py",
        "fabric.py",
        "host.py",
        "npu_inventory.py",
        "p165_node.py",
        "p165_bench.py",
    ):
        data = files.joinpath(name).read_bytes()
        digest.update(hashlib.sha256(data).digest())
        if name in ("p165_node.py", "p165_bench.py"):
            (folder / name).write_bytes(data)
    return digest.hexdigest()


def report(folder, node, revision, rc, before, after, error):
    def read(name, default):
        try:
            return json.loads((folder / name).read_text())
        except (OSError, ValueError):
            return default

    ranks = [read(f"rank-{node * LOCAL + i}.json", {}) for i in range(LOCAL)]
    children = read("children.json", {})
    rows = read("results.json", [])
    expected = [point.name for point in plan()]
    counts = [r.get("points", 0) for r in ranks]
    complete = [r.get("complete", False) for r in ranks]
    phases = [r.get("phase", "unknown") for r in ranks]
    matched = [r.get("case") for r in rows] == expected
    all_checked = all(r.get("bad_ranks") == [] for r in rows)
    measurements = "INCOMPLETE"
    if matched and all(complete) and counts == [len(expected)] * LOCAL:
        measurements = "COLLECTED" if all_checked else "REVIEW"
    clean = all(p == "destroyed" for p in phases) and children.get("exit") == [0] * LOCAL
    result = dict(
        mode="p16.5",
        node=node,
        probe_sha256=revision,
        engine_loads=0,
        measurements=measurements,
        points=len(rows),
        planned=len(expected),
        worker_phase=phases,
        last_case=[r.get("case") for r in ranks],
        worker_exit=children.get("exit"),
        reason=children.get("reason")
        if children.get("reason")
        in (
            "stop",
            "peer_failed",
            "no_progress",
            "worker_exit",
            "missing_completion",
            "teardown_timeout",
            "SystemExit",
            "KeyboardInterrupt",
        )
        else None,
        teardown="PASS" if clean else "REVIEW",
        child_exit=rc,
        release="PASS" if error is None else "REVIEW",
        release_error=error,
        before_mib=before,
        after_mib=after,
        backend="HCCL",
        expansion_mode="AIV",
        hccl_buffer_mib=1024,
        local_ranks=LOCAL,
        hidden=HIDDEN,
        npu_addresses=read("addresses.json", None),
        dtype="bf16",
        path="UNVERIFIED",
        metric="max_rank_wall_us_per_call",
        bandwidth="logical payload per direction at median time, decimal units",
        rows=rows,
    )
    save(folder / "feedback.json", result)
    return result


def run(nodes, prefixes):
    node, iface = host.local_network(nodes)
    cid, image, before = host.preflight(probe_only=True)
    folder = Path(tempfile.mkdtemp(prefix="p165.", dir=host.WORK))
    print(f"WORK={folder} NODE={node} ENGINE_LOADS=0", flush=True)
    revision = prepare(folder)
    check = npu_addresses(prefixes[node] if prefixes else None)
    save(folder / "addresses.json", check)
    print("NPU_ADDRESSES", check, flush=True)
    env = dict(
        P165_IMAGE=image,
        P165_SHA=revision,
        GLOO_SOCKET_IFNAME=iface,
        HCCL_IF_IP=nodes[node],
        HCCL_SOCKET_IFNAME=iface,
        HCCL_BUFFSIZE="1024",
        HCCL_OP_EXPANSION_MODE="AIV",
        HCCL_CONNECT_TIMEOUT="240",
        HCCL_EXEC_TIMEOUT="240",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        ASCEND_PROCESS_LOG_PATH=host.inside(folder / "ascend"),
        PYTHONFAULTHANDLER="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OMP_PROC_BIND="false",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = ["docker", "exec", "-w", host.inside(folder)]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend([cid, "python3", "-B", "p165_node.py", nodes[0], str(node)])
    # Keep Docker attached until the in-container supervisor has reaped the workers.
    with (folder / "console.log").open("w") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try:
                rc = child.wait(timeout=20)
                break
            except KeyboardInterrupt:
                (folder / "STOP").touch()
                print("STOP requested. Waiting for this job to exit.", flush=True)
            except subprocess.TimeoutExpired:
                marker = folder / f"rank-{node * LOCAL}.json"
                print(
                    "PROGRESS",
                    marker.read_text().strip() if marker.exists() else "rendezvous",
                    flush=True,
                )
    deadline = time.monotonic() + 120
    while True:
        try:
            after, error = host.devices()
        except (OSError, subprocess.SubprocessError, ValueError):
            after, error = [], "inventory_unavailable"
        if not error or time.monotonic() >= deadline:
            break
        time.sleep(3)
    result = report(folder, node, revision, rc, before, after, error)
    for key in ("measurements", "teardown", "release"):
        print(f"{key.upper()}={result[key]}")
    for row in result["rows"]:
        if row.get("calls_per_sample", 0) > 1 and "GB_s" in row:
            print("PAYLOAD", row["case"], row["direction"], row["GB_s"], "GB/s")
    code = rc or int(bool(error) or result["teardown"] != "PASS")
    if result["measurements"] != "COLLECTED":
        code = code or 2
    if not code:
        print(f"P165_DONE ENGINE_LOADS=0 NODE={node} POINTS={result['points']}")
    (folder / "exit.code").write_text(f"{code}\n")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=ipaddress.IPv4Address)
    parser.add_argument("peer", type=ipaddress.IPv4Address)
    parser.add_argument(
        "--npu-prefixes",
        nargs=2,
        type=prefix,
        metavar=("HEAD", "PEER"),
        help="Check the first three IPv4 octets on each host, read-only",
    )
    args = parser.parse_args()
    os.umask(0o077)
    host.WORK.mkdir(exist_ok=True)
    with (host.WORK / ".glm54-315-phase3.lock").open("a") as lock:
        directory = os.open(host.WORK, os.O_RDONLY)
        try:
            for fd in (lock, directory):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run([str(args.head), str(args.peer)], args.npu_prefixes)
        finally:
            os.close(directory)


def cli():
    try:
        status = main()
    except Exception as exc:
        print("BLOCKED", type(exc).__name__, str(exc))
        status = 1
    print(f"LAUNCHER_EXIT={status}")
    raise SystemExit(status)


if __name__ == "__main__":
    cli()
