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
        choices=(
            "forced",
            "cancel",
            "natural",
            "width",
            "depth",
            "prefix",
            "prefix-physical",
            "async-cancel",
            "cancel-free",
            "tp1",
        ),
    )
    p.add_argument("arm", choices=list("ABCDU"))
    p.add_argument("--devices", required=True)
    p.add_argument("--blocks", type=int, default=3072)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--sync", action="store_true")
    p.add_argument("--prompt-length", type=int, default=64)
    p.add_argument("--output-length", type=int, default=96)
    p.add_argument("--live", type=int, default=7)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", required=True)
    args = p.parse_args()
    root = args.root.resolve()
    if (
        args.arm == "U"
        and len(args.devices.split(",")) == 4
        and not (root / "initial4.done").exists()
    ):
        with (root / "initial4.log").open("w") as stream:
            rc = subprocess.run(
                [sys.executable, str(root / "before_upstream.py"), str(root)],
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=300,
            ).returncode
        (root / "initial4.done").write_text(str(rc))
    if (
        args.arm == "U"
        and len(args.devices.split(",")) == 2
        and not (root / "replay-blend.json").exists()
    ):
        with (root / "replay-blend.log").open("w") as stream:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--gpus",
                    f"device={args.devices.split(',')[0]}",
                    "-e",
                    "VLLM_PLUGINS=",
                    "-v",
                    f"{root}:{root}",
                    "--entrypoint",
                    "python",
                    args.image,
                    str(root / "replay_blend.py"),
                    str(root),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
    kit = root / "tools/experiments/h100-tp2-qualification"
    history = kit / "history"
    devices = args.devices.split(",")
    tp = len(devices)
    if (
        tp not in (1, 2, 4)
        or len(set(devices)) != tp
        or not all(i.isdecimal() for i in devices)
    ):
        p.error("select 1, 2 or 4 distinct devices")
    case = f"{args.kind}-tp{tp}-{args.arm}-{'sync' if args.sync else 'async'}-{args.blocks}"
    if args.kind == "natural" and (
        args.prompt_length,
        args.output_length,
        args.live,
    ) != (
        64,
        96,
        7,
    ):
        case += f"-p{args.prompt_length}-o{args.output_length}-c{args.live}"
    if args.eager:
        case += "-eager"
    if args.kind == "tp1" and tp != 1:
        p.error("TP1 reference requires one GPU")
    out = root / "runs" / case / uuid.uuid4().hex[:8]
    data = out / "data"
    data.mkdir(parents=True)
    scripts = out / "tools"
    scripts.mkdir()
    for file in (root / "tools").glob("*.py"):
        shutil.copy2(file, scripts / file.name)
    for file in history.iterdir():
        if file.is_file():
            (out / file.name).symlink_to(file)
    prior_victim = any((root / "runs" / case).glob("*/data/victim-recovered-0.pt"))
    trace_victim = (
        args.arm in ("B", "C")
        and os.getenv("TRACE_LAYER") == "0"
        and os.getenv("EXACT_LARGE") != "1"
    )
    follow = 0
    if trace_victim and not prior_victim:
        follow = 1
    elif (
        trace_victim
        and tp == 4
        and not any((root / "runs" / case).glob("*/data/victim-pos8-0.pt"))
    ):
        follow = 2
    container = f"q257-{out.name}"
    src = root / ("base" if args.arm == "U" else "src")
    old = args.kind in ("forced", "cancel", "cancel-free")
    widths = list(range(1, 9)) if args.arm in ("B", "U") else [1, 2, 4, 8]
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
        "vllm" if args.arm == "D" else "vllm-rlt",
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
        "4608"
        if old
        else str(args.prompt_length + args.output_length)
        if args.kind == "natural"
        else "256",
        "--max-num-seqs",
        "128" if old else str(max(8, args.live)) if args.kind == "natural" else "8",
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
        "witness.Native" if args.arm == "D" else "boundary.Worker",
        "--enable-prefix-caching"
        if args.kind.startswith("prefix")
        else "--no-enable-prefix-caching",
        "--no-async-scheduling" if args.sync else "--async-scheduling",
    ]
    if args.kind in ("natural", "async-cancel"):
        serv += [
            "--no-enable-chunked-prefill" if args.sync else "--enable-chunked-prefill",
            "--scheduler-cls",
            "ownership_witness.Sync" if args.sync else "lifecycle_probe.Async",
        ]
    if args.kind == "async-cancel":
        serv[serv.index("--worker-extension-cls") + 1] = "cancel_worker.Worker"
        serv[serv.index("--scheduler-cls") + 1] = "lifecycle_probe.ReceiptAudit"
    if old:
        serv += [
            "--scheduler-cls",
            "audit_sched.ForceAuditScheduler"
            if args.kind == "forced"
            else "audit_sched.GateSyncScheduler",
        ]
    if args.kind == "cancel-free":
        for name in (
            "--scheduler-cls",
            "--num-gpu-blocks-override",
            "--kv-cache-memory-bytes",
        ):
            i = serv.index(name)
            del serv[i : i + 2]
        serv.remove("--no-enable-extensible-kv-cache")
    if args.arm == "C":
        serv += ["--additional-config", '{"rlt_tp_decode_padding":true}']
    if args.kind == "tp1":
        serv[serv.index("--kv-cache-memory-bytes") + 1] = "300000000"
        serv[serv.index("--max-model-len") + 1] = "96"
    if args.eager:
        i = serv.index("--compilation-config")
        serv[i : i + 2] = ["--enforce-eager"]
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
        f"{scripts}:/tools:ro",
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
        "QUAL_UPSTREAM=" + ("1" if args.arm == "U" else "0"),
        "-e",
        "QUAL_JOB={}",
        "-e",
        "FOCUS_START=" + os.getenv("FOCUS_START", ""),
        "-e",
        "FOCUS_END=" + os.getenv("FOCUS_END", ""),
        "-e",
        "EXACT_LARGE=" + os.getenv("EXACT_LARGE", "0"),
        "-e",
        "DEEP=" + os.getenv("DEEP", "0"),
        "-e",
        "FOLLOW_VICTIM=" + str(follow),
        "-e",
        f"TP_N={tp}",
        "-e",
        "TRACE_LAYER=" + os.environ.get("TRACE_LAYER", "0"),
        "-e",
        "COMMON_STATE=" + ("1" if os.environ.get("FROZEN_DIR") else "0"),
        *(
            ["-v", f"{Path(os.environ['FROZEN_DIR']).resolve()}:/frozen:ro"]
            if os.environ.get("FROZEN_DIR")
            else []
        ),
        "-e",
        "DELAY_CONTROLS=" + os.environ.get("DELAY_CONTROLS", "0"),
        "-e",
        "VLLM_PLUGINS=" if args.arm == "D" else "VLLM_PLUGINS=rlt",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "PYTHONPATH=/tools:/kit:/kit/history"
        if args.arm == "D"
        else "PYTHONPATH=/src:/tools:/kit:/kit/history",
        args.image,
        *serv,
    ]
    (out / "argv.json").write_text(json.dumps(argv, indent=2))
    print(out, flush=True)
    started = time.time()
    status = {
        "case": case,
        "candidate": "8388958292cc0fad05e630ef9bfb8dc3550108a2",
        "execution_source": {
            "U": "704326a12f8a5ca5fc2cd3bdcbd04456931534d5",
            "D": "vllm@6b013f57739fd3d7d3d009921b5391b27825cc49",
        }.get(args.arm, "8388958292cc0fad05e630ef9bfb8dc3550108a2"),
        "started": started,
    }
    try:
        command(*argv)
        endpoint = command("docker", "port", container, "8000/tcp").splitlines()[0]
        (data / "endpoint").write_text(endpoint)
        for _ in range(600):
            if (
                command("docker", "inspect", "-f", "{{.State.Running}}", container)
                != "true"
            ):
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
            or (
                r["source"] is not None
                if args.arm == "D"
                else not r["source"].startswith("/src/")
            )
            or (args.kind != "cancel-free" and r["blocks"] != args.blocks)
            for r in ranks
        ):
            raise RuntimeError(
                "wrong source, rank, KV budget or TP padding eligibility"
            )
        env = dict(
            os.environ,
            QUAL_CASE=args.kind,
            QUAL_ARM=args.arm,
            QUAL_TP=str(tp),
            QUAL_PROMPT=str(args.prompt_length),
            QUAL_OUTPUT=str(args.output_length),
            QUAL_LIVE=str(args.live),
        )
        if args.kind == "forced" and args.arm == "C":
            off = root / "runs" / case.replace("-C-", "-A-")
            refs = sorted(
                off.glob("*/data/preempt_test.jsonl"), key=lambda f: f.stat().st_mtime
            )
            if refs:
                shutil.copyfile(refs[-1], out / "shared-history.jsonl")
        subprocess.run(
            [sys.executable, scripts / "gpu_client.py", "data"],
            env=env,
            cwd=out,
            timeout=1500,
            check=True,
        )
        status["client_exit"] = 0
    except BaseException as exc:
        status["error"] = repr(exc)
        raise
    finally:
        status["ended"] = time.time()
        (out / "client-status.json").write_text(json.dumps(status, indent=2))
        with (out / "engine.log").open("w") as f:
            subprocess.run(["docker", "logs", container], stdout=f, stderr=f)
        subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    # Each new run snapshots its diagnostic tools. Validate the worker before launching.
    import ast

    ast.parse((Path(__file__).parent / "boundary.py").read_text())
    main()
