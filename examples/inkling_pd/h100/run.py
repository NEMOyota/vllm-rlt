"""Run disposable H100 phases locally. Use a fresh output directory for each invocation."""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from importlib.metadata import distributions
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check import correctness  # noqa: E402
from evidence import save  # noqa: E402
from workload import replay  # noqa: E402


def capture(args, path, *, required=True, env=None):
    with path.open("w") as f:
        result = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    if result.returncode and required:
        raise RuntimeError(f"{args} exited {result.returncode}; see {path}")


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def launch(stack, cmd, log, env):
    f = stack.enter_context(log.open("w"))
    process = subprocess.Popen(
        cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    stack.callback(stop, process)
    return process


def ready(url, proc):
    until = time.monotonic() + 900
    while time.monotonic() < until and proc.poll() is None:
        try:
            if requests.get(url + "/health", timeout=3).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError(f"engine failed to become ready at {url}, exit={proc.poll()}")


def route_env():
    return {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "UCX_TLS": os.environ.get("UCX_TLS", "cuda_ipc,cuda_copy,sm,self,tcp"),
        "UCX_NET_DEVICES": os.environ.get("UCX_NET_DEVICES", "lo"),
        "UCX_PROTO_ENABLE": "y",
        "UCX_PROTO_INFO": "y",
        "UCX_LOG_LEVEL": "info",
    }


def phase_a(out):
    env = route_env()
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    if shutil.which("ucx_info"):
        capture(["ucx_info", "-d"], out / "ucx-devices.txt", required=False)
    else:
        (out / "ucx-devices.txt").write_text(
            "No system ucx_info; inspect the bundled UCX runtime in wire.log.\n"
        )
    capture(["nvidia-smi", "nvlink", "-gt", "d"], out / "nvlink-before.txt", required=False)
    capture(
        [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "-o",
            str(out / "wire"),
            sys.executable,
            str(HERE / "wire.py"),
        ],
        out / "wire.log",
        env=env,
    )
    capture(["nvidia-smi", "nvlink", "-gt", "d"], out / "nvlink-after.txt", required=False)
    capture(
        [
            "nsys",
            "export",
            "--type=sqlite",
            "-o",
            str(out / "wire.sqlite"),
            str(out / "wire.nsys-rep"),
        ],
        out / "export.log",
    )
    save(out / "wire.sqlite")


def native_stats(folder):
    groups = []
    for role in ("prefill", "decode"):
        for line in (folder / f"{role}.log").read_text(errors="replace").splitlines():
            if "Inkling NIXL transfer stats " in line:
                groups.append(
                    dict(
                        role=role,
                        statistics=json.loads(line.split("Inkling NIXL transfer stats ", 1)[1]),
                    )
                )
    (folder / "native-telemetry.json").write_text(json.dumps(groups))
    sizes = [n for g in groups for n in g["statistics"]["bytes_transferred"]]
    times = [n for g in groups for n in g["statistics"]["transfer_duration"]]
    if not sizes or len(sizes) != len(times) or not all(n > 0 for n in sizes + times):
        raise RuntimeError(
            "missing successful native-transfer bytes/durations; inspect engine logs"
        )


def serve(stack, role, arm, tp, gpus, root, folder, port, diag, profile, gate=None):
    scheduler = {"tmpfs": "pd.InklingPDScheduler", "nixl": "pd_nixl.InklingNixlScheduler"}.get(
        arm, "scheduler.LoopScheduler"
    )
    native = arm == "native_nixl"
    cli = [sys.executable, "-c", "from vllm.entrypoints.cli.main import main; main()"] if native else ["vllm-rlt"]
    cmd = [
        *cli,
        "serve",
        os.environ["MODEL_DIR"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "inkling",
        "--language-model-only",
        "--tensor-parallel-size",
        str(tp),
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--no-enable-extensible-kv-cache",
        "--max-model-len",
        "4608",
        "--max-num-seqs",
        "12",
        "--max-num-batched-tokens",
        "512",
        "--gpu-memory-utilization",
        "0.89",
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--dtype",
        "bfloat16",
        "--hf-overrides",
        '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}',
    ]
    if not native:
        cmd.extend(["--scheduler-cls", "vllm_rlt.core." + scheduler])
    env = {
        **route_env(),
        "CUDA_VISIBLE_DEVICES": gpus,
        "VLLM_PLUGINS": "" if native else "rlt",
        "VLLM_KV_CACHE_LAYOUT": os.environ.get("VLLM_KV_CACHE_LAYOUT", "LBNHC"),
        "RLT_PD_ROLE": role,
        "RLT_PD_ROOT": str(root),
        "HF_HUB_OFFLINE": "1",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
        "VLLM_NIXL_SIDE_CHANNEL_PORT": str(port + 100),
        "PYTHONPATH": str(HERE) if native else os.pathsep.join(filter(None, (str(HERE), os.environ.get("PYTHONPATH")))),
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P",
        "NCCL_DEBUG_FILE": str(folder / f"{role}-nccl-%h-%p.log"),
    }
    if os.environ.get("RLT_QUAL_SESSION") == "1":
        env.update(VLLM_SERVER_DEV_MODE="1",RLT_QUAL_OUTPUT=str(folder.resolve()))
        if arm == "nixl" and os.environ.get("RLT_QUAL_AUDIT")=="1":
            cmd[cmd.index("--scheduler-cls")+1] = "audit.AuditScheduler"
            if gate == "matched" and role == "prefill":
                cmd[cmd.index("--scheduler-cls")+1] = "round4_batch.MatchedPrefillScheduler"
        if not diag:
            cmd.extend(["--worker-extension-cls", "gate5_native.NativeObserver" if native else "witness.Observer"])
        if os.environ.get("RLT_QUAL_POOL_BYTES"):
            cmd.extend(["--kv-cache-memory-bytes", os.environ["RLT_QUAL_POOL_BYTES"]])
        if gate == "boundary":
            cmd[cmd.index("--max-num-seqs")+1]="1"
            env.update(RLT_QUAL_CANARY="1",RLT_QUAL_TRACK_PAGES="1")
    if arm in ("nixl", "native_nixl"):
        cfg = dict(
            kv_connector="NixlConnector",
            kv_buffer_device="cuda",
            kv_role="kv_producer" if role == "prefill" else "kv_consumer",
            kv_load_failure_policy="fail",
            kv_connector_extra_config=dict(backends=["UCX"]),
        )
        if not native:
            cfg["kv_connector_extra_config"]["rlt_receive_timeout_s"] = 30 if diag else 90
        cmd.extend(["--kv-transfer-config", json.dumps(cfg)])
    if diag and gate == "registration" and role == "prefill":
        cmd.append("--enable-sleep-mode")
    if diag:
        env["VLLM_SERVER_DEV_MODE"] = "1"
        env["RLT_QUAL_OUTPUT"] = str(folder.resolve())
        # Bound the diagnostic full-pool readback. Timed runs use their normal budget.
        if gate == "short":
            env["RLT_QUAL_CANARY"] = "1"
            cmd.extend(["--kv-cache-memory-bytes", str(2 << 30)])
        cmd.extend(["--worker-extension-cls", "witness.Observer"])
    if profile:
        cmd = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "-o",
            str(folder / f"{role}-cuda"),
        ] + cmd
    (folder / f"{role}-launch.json").write_text(
        json.dumps(
            {
                "argv": cmd,
                "gpu_ids": gpus,
                "plugins": env["VLLM_PLUGINS"],
                "layout": env["VLLM_KV_CACHE_LAYOUT"],
                "ucx_tls": env["UCX_TLS"],
                "side_port": port + 100,
                "profiled": profile,
            },
            indent=2,
        )
    )
    return launch(stack, cmd, folder / f"{role}.log", env)


def arm_run(arm, tp, folder, diag, profile=False, gate=None):
    folder.mkdir()
    # tmpfs is required by the reference backend. NIXL uses this for metadata only.
    with (
        tempfile.TemporaryDirectory(prefix="inkling-h100-", dir="/dev/shm") as temp,
        ExitStack() as stack,
    ):
        root = Path(temp)
        if shutil.which("vmstat"):
            launch(stack, ["vmstat", "-w", "-t", "1"], folder / "host-cpu.log", os.environ)
        launch(
            stack,
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                "--format=csv",
                "-lms",
                "200",
            ],
            folder / "gpu.csv",
            os.environ,
        )
        base = int(os.environ.get("HTTP_BASE_PORT", "19120"))
        roles = ["prefill"] if arm in {"single", "tp4"} else ["prefill", "decode"]
        peers = []
        for i in range(len(roles)):
            ports = (base + i, base + 100 + i) if arm == "nixl" else (base + i,)
            for port in ports:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
        for i, role in enumerate(roles):
            gpus = ",".join(map(str, range(tp * i, tp * (i + 1))))
            peers.append(
                (
                    f"http://127.0.0.1:{base + i}",
                    serve(stack, role, arm, tp, gpus, root, folder, base + i, diag, profile, gate),
                )
            )
        for url, proc in peers:
            ready(url, proc)
        p, d = peers[0][0], peers[-1][0]
        if diag:
            for role, (url, _) in zip(roles, peers, strict=True):
                response = requests.post(
                    url + "/collective_rpc",
                    json={"method": "registered_regions", "args": []},
                    timeout=60,
                )
                response.raise_for_status()
                record = response.json()
                (folder / f"{role}-regions.json").write_text(json.dumps(record))
                for item in record["results"]:
                    if item["views"] != 96 or item["host_staging"] or not item["region_count"]:
                        raise ValueError("incomplete device cache registration")
            if gate == "init":
                return
            capture(["nvidia-smi", "nvlink", "-gt", "d"], folder / "nvlink-before.txt")
            try:
                correctness(p, d, root, tp, folder, gate)
            except Exception:
                for label in ("ref", "src", "dst"):
                    if (root / label).is_dir():
                        shutil.copytree(root / label, folder / f"failed-{label}")
                raise
            finally:
                capture(
                    ["nvidia-smi", "nvlink", "-gt", "d"],
                    folder / "nvlink-after.txt",
                    required=False,
                )
        if gate is None:
            replay(p, d, root, arm, tp, folder / "requests.jsonl", smoke=diag or profile)
    if arm == "nixl":
        native_stats(folder)
    if profile:
        for role in roles:
            path = folder / f"{role}-cuda"
            capture(
                [
                    "nsys",
                    "export",
                    "--type=sqlite",
                    "-o",
                    str(path) + ".sqlite",
                    str(path) + ".nsys-rep",
                ],
                folder / f"{role}-export.log",
            )
            save(str(path) + ".sqlite")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=["A", "B", "C", "D", "two", "four", "init", "short", "chunk", "life", "perf-two"],
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    n = 2 if args.phase not in ("C", "D", "four") else 4
    if len(devices) < n or any(
        "H100" not in x or not ("SXM" in x or "80GB HBM3" in x) for x in devices[:n]
    ):
        raise SystemExit("the selected devices must be H100 SXM")
    capture(["nvidia-smi", "topo", "-m"], out / "topology.txt")
    matrix = {}
    for line in (out / "topology.txt").read_text().splitlines():
        cols = line.split()
        if cols and cols[0].startswith("GPU") and cols[0][3:].isdigit():
            matrix[cols[0]] = cols[1 : 1 + n]
    if any(not matrix[f"GPU{i}"][j].startswith("NV") for i in range(n) for j in range(n) if i != j):
        raise RuntimeError("topology does not show NVLink between all selected GPUs")
    capture(["nvidia-smi", "topo", "-p2p", "r"], out / "peer-read.txt")
    capture(["nvidia-smi", "-q"], out / "gpus.txt")
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
    (out / "packages.txt").write_text("\n".join(packages) + "\n")
    if revision := os.environ.get("RLT_SOURCE_COMMIT"):
        (out / "commit.txt").write_text(revision + "\n")
    else:
        capture(["git", "-C", str(HERE), "rev-parse", "HEAD"], out / "commit.txt")
    phases = {"two": "AB", "four": "CD"}.get(args.phase, args.phase)
    if set(phases) - {"A"}:
        checkpoint = Path(os.environ["MODEL_DIR"]).resolve()
        shutil.copyfile(checkpoint / "config.json", out / "model-config.json")
        (out / "model-path.txt").write_text(str(checkpoint))
    if args.phase in ("init", "short", "chunk", "life"):
        arm_run("nixl", 1, out / args.phase, True, profile=args.phase == "short", gate=args.phase)
        return
    if args.phase == "perf-two":
        for arm in ("single", "dual", "tmpfs", "nixl"):
            arm_run(arm, 1, out / arm, False)
        return
    for phase in phases:
        if phase == "A":
            phase_a(out)
        elif phase in "BC":
            arm_run("nixl", 1 if phase == "B" else 2, out / f"phase-{phase}", True)
            if phase == "C":
                for arm in ("dual", "tmpfs", "nixl"):
                    arm_run(arm, 2, out / f"route-{arm}", False, True)
        else:
            for arm, tp in [("dual", 2), ("tp4", 4), ("tmpfs", 2), ("nixl", 2)]:
                arm_run(arm, tp, out / arm, False)
    print(
        "Runs finished. Review route traces and fault evidence against H100-QUALIFICATION-PLAN.md."
    )


if __name__ == "__main__":
    main()
