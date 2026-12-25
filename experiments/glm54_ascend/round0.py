"""Single-host GLM-5.4 native Round 0. Run via run_native.sh in the Ascend container."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import suppress
from pathlib import Path
from typing import Any

from .device_guard import PROTECTED_PORT, check_idle, check_visible
from .env_fingerprint import ARCHS, PLUGINS, fingerprint, npu_snapshot
from .export_feedback import export, save
from .native_smoke import CheckFailed, Client
from .worker_probe import SNAPSHOT_RECEIPT, SNAPSHOT_REQUEST, summarize_workers, valid_receipt

MODULE = "experiments.glm54_ascend"
HOST = "127.0.0.1"


def command(port: int, alias: str, plain: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        "MODEL_DIR",
        "--served-model-name",
        alias,
        "--host",
        HOST,
        "--port",
        str(port),
        *"--tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel".split(),
        *"--quantization ascend --dtype bfloat16 --language-model-only --enforce-eager".split(),
        *"--kv-cache-dtype int8 --block-size 128 --gpu-memory-utilization 0.96".split(),
        *"--async-scheduling --enable-chunked-prefill --no-enable-prefix-caching".split(),
        *"--max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 4".split(),
        *"--generation-config vllm --seed 0 --logprobs-mode raw_logits".split(),
    ]
    if not plain:
        cmd.extend(["--worker-extension-cls", f"{MODULE}.worker_probe.NativeSnapshot"])
        cmd.extend(["--middleware", f"{MODULE}.worker_probe.snapshot_middleware"])
    return cmd


def platform_check(run: Path, env: dict[str, str], part: str) -> dict:
    path = run / f"{part}.json"
    with (run / f"{part}.log").open("wb") as log:
        try:
            code = subprocess.run(
                [sys.executable, "-m", f"{MODULE}.env_fingerprint", str(path)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=120,
            ).returncode
        except subprocess.TimeoutExpired:
            return {"timeout": True}
    return {"exit": code, **(json.loads(path.read_bytes()) if code == 0 else {})}


def preflight(run: Path, env: dict[str, str], data: dict) -> None:
    visible = env["ASCEND_RT_VISIBLE_DEVICES"]
    check_visible(visible)
    data["visible"] = visible
    data["empty_plugins"] = platform_check(run, dict(env, VLLM_PLUGINS=""), "empty")
    native = data["ascend_plugins"] = platform_check(run, env, "ascend")
    if native.get("device") != "npu" or native.get("npu_count") != 8:
        raise CheckFailed("ascend_platform_or_device_count")
    inventory = data["before"].get("model_health", [])
    if any(health != "OK" for _, health in inventory):
        raise CheckFailed("unhealthy_npu")
    # Some runtimes report only "Ascend910B". An explicit SKU disagreement
    # cannot be explained by that abbreviation.
    if any(
        re.search(r"9\d\d[A-Z]\d+", name) and not name.endswith("910B3")
        for name in native["device_names"]
    ):
        raise CheckFailed("expected_910b3")
    if native["rlt_imported"] or any(
        not native["registry"][name].startswith("vllm_ascend.models.glm54.") for name in ARCHS
    ):
        raise CheckFailed("unexpected_model_registration")


def stop_server(proc: subprocess.Popen, metrics: dict) -> None:
    # Let the API server drain before cleaning up a failed process group.
    metrics["exit_before_shutdown"] = proc.poll()
    if proc.returncode is None:
        proc.terminate()
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=60)
    # A failed API process can leave workers in its private session.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
        metrics["forced_kill"] = True
    metrics["server_exit"] = proc.wait(timeout=10)


def capture_workers(run: Path, client: Client, metrics: dict) -> None:
    """Complete and inspect the live RPC before allowing server shutdown."""
    metrics["phase"] = "worker_snapshot"
    (run / SNAPSHOT_REQUEST).touch(exist_ok=False)
    try:
        client.check_model()
        try:
            receipt = json.loads((run / SNAPSHOT_RECEIPT).read_bytes())
        except FileNotFoundError as exc:
            raise CheckFailed("worker_snapshot_not_acknowledged") from exc
        metrics["worker_snapshot"] = receipt
        if "error" in receipt:
            raise CheckFailed("worker_snapshot_rpc_failed")
        if not valid_receipt(receipt):
            raise CheckFailed("worker_snapshot_ranks_mismatch")
    finally:
        metrics["workers"] = summarize_workers(run)


def serve(
    run: Path, args: argparse.Namespace, env: dict, cmd: list[str], client: Client, metrics: dict
) -> None:
    with socket.socket() as check:
        # Match vLLM's create_server_socket: allow TIME_WAIT, never share a listener.
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            check.bind((HOST, args.port))
        except OSError as exc:
            raise CheckFailed("port_unavailable") from exc
    start = time.monotonic()
    with (run / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while True:
                if proc.poll() is not None:
                    raise CheckFailed("server_exited")
                remaining = args.startup_timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise CheckFailed("startup_timeout")
                if client.ready(min(remaining, 2)):
                    break
                time.sleep(min(remaining, 1))
            metrics.update(startup_s=round(time.monotonic() - start, 3), phase="smoke")
            client.smoke(metrics)
            metrics["native"] = "PASS"
            metrics["loaded"] = npu_snapshot(run, "loaded")
            if not args.plain_native:
                capture_workers(run, client, metrics)
            metrics["phase"] = "shutdown"
        finally:
            stop_server(proc, metrics)
    if (
        metrics["exit_before_shutdown"] is not None
        or metrics.get("forced_kill")
        or metrics["server_exit"] not in (0, -signal.SIGTERM, 128 + signal.SIGTERM)
    ):
        raise CheckFailed("unexpected_server_exit")


def run_round(run: Path, args: argparse.Namespace, data: dict, metrics: dict) -> None:
    model = Path(os.environ["MODEL_DIR"]).resolve() if os.getenv("MODEL_DIR") else None
    alias = f"glm54-{secrets.token_hex(4)}"
    cmd = command(args.port, alias, args.plain_native)
    metrics["command"] = shlex.join(["python3", *cmd[1:]]).replace("MODEL_DIR", '"$MODEL_DIR"')
    metrics["plugins"] = PLUGINS
    data.update(fingerprint(run, model))
    if args.dry_run:
        metrics["status"] = "DRY_RUN"
        return
    metrics["phase"] = "allocation"
    if args.port == PROTECTED_PORT:
        raise CheckFailed("reserved_8078")
    check_idle(data["before"], exclusive=args.exclusive)
    metrics["phase"] = "preflight"
    save(run, data, metrics)
    env = dict(
        os.environ,
        VLLM_PLUGINS=PLUGINS,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_SERVER_DEV_MODE="0",
        GLM54_ROUND0_RUN=str(run),
    )
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    preflight(run, env, data)
    if model is not None and data["checkpoint"]["errors"]:
        raise CheckFailed("invalid_checkpoint")
    if args.probe_only:
        metrics["status"] = "PROBE_ONLY"
        return
    if model is None:
        raise CheckFailed("missing_local_model")
    check_idle(npu_snapshot(run, "prelaunch"), exclusive=args.exclusive)
    cmd[cmd.index("MODEL_DIR")] = str(model)
    metrics.update(phase="startup", native="FAIL")
    save(run, data, metrics)
    env["VLLM_API_KEY"] = secrets.token_urlsafe(32)
    client = Client(args.port, alias, env["VLLM_API_KEY"], run, args.request_timeout)
    print("Starting native TP8 + EP8. Local log:", run / "server.log", flush=True)
    serve(run, args, env, cmd, client, metrics)
    metrics["phase"] = "evidence"
    metrics["status"] = "COMPLETE"


def interrupted(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "glm54-round0-runs")
    parser.add_argument("--exclusive", action="store_true", help="confirm 8 dedicated idle NPUs")
    parser.add_argument("--port", type=int, default=18123)
    parser.add_argument("--startup-timeout", type=int, default=1800, help="seconds")
    parser.add_argument("--request-timeout", type=int, default=180, help="seconds per HTTP request")
    parser.add_argument("--plain-native", action="store_true", help="omit the live worker probe")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="static inventory only")
    mode.add_argument("--probe-only", action="store_true", help="also test plugins without weights")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or min(args.startup_timeout, args.request_timeout) < 1:
        parser.error("invalid port or timeout")
    root = args.output_root.resolve()
    if root.is_relative_to(Path.cwd()):
        parser.error("use an output directory outside the checkout")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="round0-", dir=root))
    print(f"RUN_DIR={run}", flush=True)
    signal.signal(signal.SIGTERM, interrupted)
    return execute(run, args)


def execute(run: Path, args: argparse.Namespace) -> int:
    """Run one private native check in an existing empty directory."""
    start = time.monotonic()
    data: dict[str, Any] = {}
    metrics: dict[str, Any] = {
        "schema": 3,
        "round": "0A" if args.dry_run else "0B",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "startup_timeout_s": args.startup_timeout,
        "request_timeout_s": args.request_timeout,
        "phase": "fingerprint",
        "status": "INTERRUPTED",
        "native": "NOT_RUN",
        "worker_probe": not args.plain_native,
    }
    try:
        run_round(run, args, data, metrics)
    except (Exception, KeyboardInterrupt) as exc:
        (run / "controller.log").write_text(traceback.format_exc())
        metrics.update(
            status="FAIL", failure=str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
        )
    if metrics["native"] != "NOT_RUN":
        metrics["after"] = npu_snapshot(run, "after")
    metrics["elapsed_s"] = round(time.monotonic() - start, 3)
    save(run, data, metrics)
    return export(run)


if __name__ == "__main__":
    raise SystemExit(main())
