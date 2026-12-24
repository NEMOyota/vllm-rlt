"""Single-node H100 comparison, two isolated TP1 services per arm."""

import argparse
import asyncio
import importlib.util
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import httpx
from measure import measure, save
from plan import (
    ARMS,
    CANDIDATE,
    OPTIONS,
    PIN,
    ROOT,
    SEQS,
    SESSIONS,
    cfg,
    formals,
    protocol,
    sha,
    spec,
)


def source(arm):
    return ROOT


MODEL = Path("/opt/rlt-runtime/models/inkling-mini-varloop")
PLAN_SHA = sha(ROOT / "matrix.json")


def verify(folder, name):
    for line in (ROOT / name).read_text().splitlines():
        expected, path = line.split(maxsplit=1)
        actual = sha(folder / path.strip())
        if actual != expected:
            raise ValueError(f"{path} source mismatch, expected {expected}, found {actual}")


def ports(arm):
    base = 22100 + OPTIONS.index(arm) * 4
    return {"P": base, "D": base + 1}


def arm_version(arm):
    return PIN if spec(arm)[2] else (source(arm) / "REVISION").read_text().strip()


def config(arm, role, work):
    native = spec(arm)[2]
    t = cfg(arm, role)
    port = ports(arm)[role]
    mod = "vllm.entrypoints.cli.main" if native else "vllm_rlt.entrypoints.cli"
    cmd = [
        sys.executable,
        "-c",
        f"from {mod} import main; main()",
        "serve",
        str(MODEL),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--language-model-only",
        "--served-model-name",
        "inkling",
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4608",
        "--max-num-seqs",
        str(SEQS),
        "--max-num-batched-tokens",
        "512",
        "--no-enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.89",
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--no-async-scheduling",
        "--enable-chunked-prefill",
        "--jit-monitor-verbose",
        "--worker-extension-cls",
        "pd_audit.PDAudit",
        "--hf-overrides",
        json.dumps({"text_config": {"loop_num_passes": 3, "loop_share_cache": False}}),
        "--no-enable-extensible-kv-cache",
        "--kv-cache-memory-bytes",
        str(t["budget"]),
        "--num-gpu-blocks-override",
        str(t["blocks"]),
    ]
    if t["eager"]:
        cmd += ["--enforce-eager"]
    else:
        settings = dict(mode=0, cudagraph_mode=t["mode"])
        if t["pw"]:
            settings.update(
                use_breakable_cudagraph=True, prefill_cudagraph_capture_token_sizes=t["pw"]
            )
        if t["widths"]:
            settings["decode_cudagraph_capture_request_sizes"] = t["widths"]
        cmd += ["--compilation-config", json.dumps(settings)]
    paths = [ROOT / "scripts"]
    if not native:
        paths = [ROOT, ROOT / "meta", *paths]
        if not t["dual"]:
            scheduler = (
                "pd_life.AuditScheduler"
                if t["life"]
                else "vllm_rlt.core.pd_nixl.InklingNixlScheduler"
            )
            cmd += ["--scheduler-cls", scheduler]
    if not t["dual"]:
        extra = {"backends": ["UCX"]}
        if not native:
            extra.update(rlt_graph_padding=t["pad"])
        cmd += [
            "--kv-transfer-config",
            json.dumps(
                dict(
                    kv_connector="NixlConnector",
                    kv_buffer_device="cuda",
                    kv_role="kv_producer" if role == "P" else "kv_consumer",
                    kv_load_failure_policy="fail",
                    kv_connector_extra_config=extra,
                )
            ),
        ]
    if t["profiling"]:
        cmd += [
            "--profiler-config",
            json.dumps(
                dict(
                    profiler="torch",
                    torch_profiler_dir=str(work / role / "trace"),
                    torch_profiler_with_stack=False,
                    torch_profiler_use_gzip=True,
                    ignore_frontend=True,
                    torch_profiler_record_shapes=False,
                    torch_profiler_with_memory=False,
                    torch_profiler_dump_cuda_time_total=False,
                )
            ),
        ]
    env = dict(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0" if role == "P" else "1",
        VLLM_PLUGINS="" if native else "rlt",
        VLLM_NO_USAGE_STATS="1",
        VLLM_KV_CACHE_LAYOUT="LBNHC",
        HF_HUB_OFFLINE="1",
        VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(port + 100),
        VLLM_SERVER_DEV_MODE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        NCCL_DEBUG="INFO",
        NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P",
        NCCL_DEBUG_FILE=str(work / f"{role}-nccl-%h-%p.log"),
        UCX_PROTO_ENABLE="y",
        UCX_PROTO_INFO="y",
        UCX_TLS="cuda_ipc,cuda_copy,sm,self,tcp",
        UCX_LOG_LEVEL="info",
        UCX_NET_DEVICES="lo",
        VLLM_LOGGING_CONFIG_PATH=str(ROOT / "logging.json"),
    )
    if t["life"]:
        env["PD_LIFE_DIR"] = str(work)
    if t["dual"]:
        env.pop("VLLM_NIXL_SIDE_CHANNEL_HOST")
        env.pop("VLLM_NIXL_SIDE_CHANNEL_PORT")
    return cmd, env


def gpu(*args):
    return subprocess.check_output(["nvidia-smi", *args], timeout=12, text=True)


def busy():
    return gpu("--query-compute-apps=pid", "--format=csv,noheader").strip()


def dry():
    plans = protocol()
    assert json.loads((ROOT / "matrix.json").read_text()) == json.loads(json.dumps(plans))
    assert (ROOT / "REVISION").read_text().strip() == CANDIDATE
    assert (ROOT / "vllm_rlt/core/pd_nixl.py").is_file()
    for a in OPTIONS:
        for role in ("P", "D"):
            c = cfg(a, role)
            cmd, env = config(a, role, ROOT)
            assert (env["VLLM_PLUGINS"] == "") == c["native"]
            assert ("--scheduler-cls" in cmd) == (not c["native"] and not c["dual"])
            assert ("--kv-transfer-config" in cmd) != c["dual"]
            assert ("--profiler-config" in cmd) == c["profiling"]
            assert ("--enforce-eager" in cmd) == c["eager"]
        rows = list(formals(a))
        assert len(rows) == len(set(rows)) == (0 if a not in ARMS else 84 if spec(a)[4] else 27)
    assert len(set(SESSIONS)) == len(OPTIONS) == len(SESSIONS)
    print("DRY RUN", PLAN_SHA, "formal", sum(len(x) for x in plans["formal"].values()), flush=True)


def preflight(out):
    dry()
    spec = importlib.util.find_spec("vllm")
    assert spec and spec.origin
    verify(Path(spec.origin).parent, "vllm-source.sha256")
    verify(MODEL, "model.sha256")
    rows = (
        gpu(
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        )
        .strip()
        .splitlines()
    )
    assert len(rows) == 2 and all(
        "H100 80GB HBM3" in r and int(r.split(",")[1]) >= 79000 for r in rows
    ), rows
    topo = gpu("topo", "-m")
    assert "NV" in topo and not busy(), topo
    (out / "topology.txt").write_text(topo)
    import importlib.metadata as md

    packages = {}
    for k in (
        "vllm",
        "torch",
        "nixl",
        "nixl-cu13",
        "flashinfer-python",
        "triton",
        "transformers",
        "httpx",
    ):
        try:
            packages[k] = md.version(k)
        except md.PackageNotFoundError:
            pass
    assert packages["vllm"].startswith("0.35.0rc0")
    save(
        out / "environment.json",
        dict(
            gpus=rows,
            packages=packages,
            vllm_pin=PIN,
            version=sys.version,
            plan_sha256=PLAN_SHA,
        ),
    )
    for arm in OPTIONS:
        for port in ports(arm).values():
            for n in (port, port + 100):
                with socket.socket() as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind(("127.0.0.1", n))


def stop(children):
    for p in children:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    end = time.monotonic() + 22
    for p in children:
        try:
            p.wait(timeout=max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for p in children:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=5)
    for _ in range(24):
        if not busy():
            return
        time.sleep(0.5)
    raise RuntimeError("workers still own the GPU, stopping this campaign")


async def pair(arm, out):
    if busy():
        raise RuntimeError("GPUs occupied")
    work = out / arm
    work.mkdir()
    children = []
    svc = {}
    urls = {r: f"http://127.0.0.1:{port}" for r, port in ports(arm).items()}
    start = time.monotonic()
    times = {}
    print(time.strftime("%H:%M:%S"), "starting", arm, arm_version(arm), flush=True)
    try:
        save(
            work / "version.json",
            dict(
                arm=arm,
                commit=arm_version(arm),
                profiler_control_metadata_only=bool(not spec(arm)[2] and not spec(arm)[3]),
                controller_sha256=sha(ROOT / "vllm_rlt/core/pd_nixl.py"),
                plan=PLAN_SHA,
                formals=list(formals(arm)),
            ),
        )
        for role in urls:
            (work / role / "trace").mkdir(parents=True)
            cmd, delta = config(arm, role, work)
            save(work / f"{role}-settings.json", delta)
            (work / f"{role}-argv.sh").write_text(shlex.join(cmd) + "\n")
            with (work / f"{role}.log").open("x") as f:
                proc = subprocess.Popen(
                    cmd,
                    env={**os.environ, **delta},
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=work,
                    start_new_session=True,
                )
            children.append(proc)
            svc[role] = proc
        async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
            while len(times) < 2:
                for r, proc in svc.items():
                    if proc.poll() is not None:
                        raise RuntimeError(f"{r} exited {proc.returncode}, inspect {arm}/{r}.log")
                    if r in times:
                        continue
                    try:
                        resp = await client.get(urls[r] + "/health")
                        if resp.is_success:
                            times[r] = time.monotonic() - start
                            print(arm, r, "ready", round(times[r], 1), flush=True)
                    except httpx.HTTPError:
                        pass
                if time.monotonic() - start > 420:
                    raise TimeoutError(f"startup {arm}")
                if len(times) < 2:
                    await asyncio.sleep(0.6)
        save(work / "startup.json", times)
        with (work / "gpu.csv").open("x") as f:
            children.append(
                subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,clocks.current.sm,temperature.gpu,power.draw,memory.used,utilization.gpu",
                        "--format=csv,nounits",
                        "-lms",
                        "300",
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        await asyncio.wait_for(measure(arm, work, urls), timeout=4500)
    except Exception:
        (work / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        stop(children)
        print(
            time.strftime("%H:%M:%S"),
            "released",
            arm,
            round(time.monotonic() - start, 1),
            flush=True,
        )


def main():
    if not __debug__:
        raise RuntimeError("Python assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=OPTIONS, default=list(SESSIONS))
    args = parser.parse_args()
    if args.dry_run:
        dry()
        return
    if not args.dry_run and set(args.arms).intersection(ARMS):
        raise ValueError("This copy is for diagnostics only. Use the frozen kit for measurement.")
    assert args.out and args.out.is_absolute() and len(set(args.arms)) == len(args.arms)
    args.out.mkdir()
    preflight(args.out)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    for arm in args.arms:
        asyncio.run(pair(arm, args.out))
        save(
            args.out / arm / "complete.json",
            dict(arm=arm, finish=time.time(), formal=len(list(formals(arm)))),
        )
        if os.environ.get("PD_STORAGE"):
            subprocess.run(
                [
                    "bash",
                    str(ROOT / "pack.sh"),
                    str(args.out.parent),
                    os.environ["PD_STORAGE"],
                    arm,
                ],
                check=True,
                timeout=360,
            )
        print("STAGE COMPLETE", arm, flush=True)
    print("ALL RELEASED", flush=True)


if __name__ == "__main__":
    main()
