"""Run one isolated 3080 qualification attempt. Preserve its complete engine log."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests


def command(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "kind",
        choices=("forced", "cancel", "natural", "width", "prefix", "async-cancel", "cancel-free"),
    )
    p.add_argument("arm", choices=list("ABCU"))
    p.add_argument("--devices", required=True)
    p.add_argument("--blocks", type=int, default=3072)
    p.add_argument("--sync", action="store_true")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", required=True)
    args = p.parse_args()
    root = args.root.resolve()
    kit = root / "tools/experiments/h100-tp2-qualification"
    history = kit / "history"
    devices = args.devices.split(",")
    tp = len(devices)
    if tp not in (1, 2, 4) or len(set(devices)) != tp or not all(i.isdecimal() for i in devices):
        p.error("select 1, 2 or 4 distinct devices")
    case = f"{args.kind}-tp{tp}-{args.arm}-{'sync' if args.sync else 'async'}-{args.blocks}"
    out = root / "runs" / case / uuid.uuid4().hex[:8]
    data = out / "data"
    data.mkdir(parents=True)
    for file in history.iterdir():
        if file.is_file():
            (out / file.name).symlink_to(file)
    container = f"q257-{out.name}"
    src = root / ("base" if args.arm == "U" else "src")
    old = args.kind in ("forced", "cancel", "cancel-free")
    widths = list(range(1, 9)) if args.arm == "B" else [1, 2, 4, 8]
    if old:
        widths += [16, 32, 64, 128]
    graph = dict(
        mode=0,
        cudagraph_mode="FULL_AND_PIECEWISE",
        use_breakable_cudagraph=True,
        prefill_cudagraph_capture_token_sizes=[16, 64, 128],
        decode_cudagraph_capture_request_sizes=widths,
    )
    serv = [
        "vllm-rlt",
        "serve",
        "/model",
        "--language-model-only",
        "--served-model-name",
        "inkling",
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--max-model-len",
        "4608" if old else "256",
        "--max-num-seqs",
        "128" if old else "8",
        "--max-num-batched-tokens",
        "512" if old else "256",
        "--gpu-memory-utilization",
        "0.90",
        "--no-enable-extensible-kv-cache",
        "--num-gpu-blocks-override",
        str(args.blocks),
        "--kv-cache-memory-bytes",
        "4000000000",
        "--hf-overrides",
        '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}',
        "--compilation-config",
        json.dumps(graph),
        "--worker-extension-cls",
        "plugin_probe.Plugin",
        "--enable-prefix-caching" if args.kind == "prefix" else "--no-enable-prefix-caching",
        "--no-async-scheduling" if args.sync else "--async-scheduling",
    ]
    if args.kind in ("natural", "async-cancel"):
        serv += [
            "--no-enable-chunked-prefill" if args.sync else "--enable-chunked-prefill",
            "--scheduler-cls",
            "lifecycle_probe.Sync" if args.sync else "lifecycle_probe.Async",
        ]
    if args.kind == "async-cancel":
        serv[serv.index("--scheduler-cls") + 1] = "lifecycle_probe.ReceiptAudit"
    if old:
        serv += [
            "--scheduler-cls",
            "audit_sched.ForceAuditScheduler"
            if args.kind == "forced"
            else "audit_sched.GateSyncScheduler",
        ]
    if args.kind == "cancel-free":
        for name in ("--scheduler-cls", "--num-gpu-blocks-override", "--kv-cache-memory-bytes"):
            i = serv.index(name)
            del serv[i : i + 2]
        serv.remove("--no-enable-extensible-kv-cache")
    if args.arm == "C":
        serv += ["--additional-config", '{"rlt_tp_decode_padding":true}']
    argv = [
        "docker",
        "run",
        "-d",
        "--name",
        container,
        "--gpus",
        f'"device={args.devices}"',
        "--shm-size=8g",
        "-p",
        "127.0.0.1::8000",
        "-v",
        f"{src}:/src:ro",
        "-v",
        f"{args.model}:/model:ro",
        "-v",
        f"{kit}:/kit:ro",
        "-v",
        f"{root}/tools:/tools:ro",
        "-v",
        f"{data}:/data",
        "-v",
        f"{root}/cache:/cache",
        "-v",
        f"{root}/kernel-cache/flashinfer:/root/.cache/flashinfer",
        "-v",
        f"{root}/kernel-cache/.humming:/root/.humming",
        "-e",
        "XDG_CACHE_HOME=/cache",
        "-e",
        "QUAL_DATA=/data",
        "-e",
        "QUAL_JOB={}",
        "-e",
        "VLLM_PLUGINS=rlt",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "PYTHONPATH=/src:/tools:/kit:/kit/history",
        args.image,
        *serv,
    ]
    (out / "argv.json").write_text(json.dumps(argv, indent=2))
    print(out, flush=True)
    try:
        command(*argv)
        endpoint = command("docker", "port", container, "8000/tcp").splitlines()[0]
        (data / "endpoint").write_text(endpoint)
        for _ in range(600):
            if command("docker", "inspect", "-f", "{{.State.Running}}", container) != "true":
                raise RuntimeError("engine exited during startup")
            try:
                if requests.get(f"http://{endpoint}/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("engine readiness")
        reply = requests.post(
            f"http://{endpoint}/collective_rpc",
            json={"method": "qualification_config", "args": []},
            timeout=60,
        )
        reply.raise_for_status()
        ranks = reply.json()["results"]
        (data / "ranks.json").write_text(json.dumps(ranks, indent=2))
        if sorted(r["rank"] for r in ranks) != list(range(tp)) or any(
            r["tp"] != tp
            or r["enabled"] != (args.arm == "C" and tp > 1)
            or not r["source"].startswith("/src/")
            or (args.kind != "cancel-free" and r["blocks"] != args.blocks)
            for r in ranks
        ):
            raise RuntimeError("wrong source, rank, KV budget or TP padding eligibility")
        env = dict(os.environ, QUAL_CASE=args.kind, QUAL_ARM=args.arm, QUAL_TP=str(tp))
        if args.kind == "forced" and args.arm == "C":
            off = root / "runs" / case.replace("-C-", "-A-")
            refs = sorted(off.glob("*/data/preempt_test.jsonl"), key=lambda f: f.stat().st_mtime)
            if refs:
                shutil.copyfile(refs[-1], out / "shared-history.jsonl")
        subprocess.run(
            [sys.executable, Path(__file__).with_name("gpu_client.py").resolve(), "data"],
            env=env,
            cwd=out,
            timeout=1500,
            check=True,
        )
    finally:
        with (out / "engine.log").open("w") as f:
            subprocess.run(["docker", "logs", container], stdout=f, stderr=f)
        subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
