"""Rerun only the unresolved diagnostics. No RunPod API or production edits."""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

from quality import compare_case, one, read, save

HERE = Path(__file__).resolve().parent
CODE = "df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba"
PIN = "6b013f57739fd3d7d3d009921b5391b27825cc49"
DATA = {
    "checkpoint.json": "7b6cafbe0542e3e8fe0c485f9fd76f8723172b1583955a974528373c016ae727",
    "launches.json": "14fce4054e64a87ad5428d97fc76287917c469933f450cccbfc15c277a5a3180",
    "qualification/samples.json": "7ca56d6d44bbf2d20f4e3bedba5293c089ca8ca939b450e5f7e4a9d452f1f7fb",
    "qualification/w5-ids.json": "0e436a6a1fa776f4934874d8547d2b06a857d733a107d4e79894dd49eb7c106c",
}


def verify(folder, mapping):
    for name, digest in mapping.items():
        path = folder / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise RuntimeError("hash mismatch for " + str(path))


def pinned(directory, name):
    checks = {
        p: h
        for h, p in (
            line.split(None, 1) for line in (HERE / name).read_text().splitlines()
        )
    }
    verify(directory, checks)


def command(args, arm, role, work):
    native = arm in ("A", "S")
    life = arm == "lifecycle"
    manifest = read(HERE.parent / "launches.json")["launches"]
    row = one(
        [
            x
            for x in manifest
            if x["session"] == ("life2" if life else "final")
            and x["role"] == role
            and x["arm"] == arm
        ],
        "archived launch",
    )
    cmd = list(row["argv"])
    env = dict(row["recorded_environment"])
    entry = "vllm.entrypoints.cli.main" if native else "vllm_rlt.entrypoints.cli"
    if cmd[1:4] != ["-c", f"from {entry} import main; main()", "serve"]:
        raise ValueError("unexpected runner")
    cmd[0], cmd[4] = sys.executable, str(args.model)
    port = args.port + int(role == "D")
    cmd[cmd.index("--port") + 1] = str(port)
    cmd[cmd.index("--worker-extension-cls") + 1] = "hooks.Qualification"
    if life:
        cmd[cmd.index("--scheduler-cls") + 1] = "race_scheduler.RaceScheduler"
        env.pop("PD_LIFE_DIR", None)
        if args.transport == "tcp":
            # Independent GPU-buffer test using UCX TCP staging. Never count as IPC.
            env.update(
                UCX_TLS="tcp,cuda_copy",
                UCX_TCP_TX_SEG_SIZE="4k",
                UCX_TCP_RX_SEG_SIZE="8k",
            )
    if arm == "F" and args.mode in ("all", "w5"):
        cmd += ["--middleware", "hooks.ObserveHTTP"]
    paths = [HERE] if native else [args.source, HERE / "meta", HERE]
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PD261_OUT=str(work),
        PD261_ROLE=role,
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(port + 100),
        NCCL_DEBUG_FILE=str(work / f"{role}-nccl-%h-%p.log"),
        VLLM_LOGGING_CONFIG_PATH=str(HERE / "logging.json"),
    )
    if (
        env["VLLM_PLUGINS"] != ("" if native else "rlt")
        or cmd[cmd.index("--host") + 1] != "127.0.0.1"
    ):
        raise ValueError("plugin isolation or localhost guard")
    if "--profiler-config" in cmd:
        raise ValueError("no profiling during diagnostics")
    return cmd, env, f"http://127.0.0.1:{port}", row["effective"]


def gpu(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=10)


def preflight(args):
    if sys.flags.optimize or sys.version_info < (3, 11):
        raise ValueError("use unoptimized Python 3.11+")
    verify(HERE.parent, DATA)

    def git(*cmd):
        return subprocess.check_output(
            ["git", "-C", str(args.source), *cmd], text=True
        ).strip()

    if git("rev-parse", "HEAD") != CODE or git(
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "vllm_rlt",
        "examples/inkling_pd",
    ):
        raise ValueError("supply a clean PR checkout at " + CODE)
    samples = read(HERE / "samples.json")
    for s in samples:
        paired = s["identity"]
        for arm, values in s["running"].items():
            assert len(values) == 3
            for entry in values:
                n = len(s["history"])
                assert (
                    s["history"] == entry["ids"][:n]
                    and entry["ids"][n] == s["next_token"][arm]
                )
                assert n == int(paired["first_different_position_0"])
    assert len(samples) == 3 and len(read(HERE / "w5-ids.json")) == 64
    if args.mode == "dry":
        for arm in ["A", "G", "S", "F", "lifecycle"]:
            for role in ("P", "D"):
                c, e, url, _ = command(args, arm, role, Path("/tmp/offline") / arm)
                cfg = json.loads(c[c.index("--kv-transfer-config") + 1])
                assert cfg["kv_connector"] == "NixlConnector"
                assert cfg["kv_role"] == (
                    "kv_producer" if role == "P" else "kv_consumer"
                )
                assert int(e["CUDA_VISIBLE_DEVICES"]) == int(role == "D")
                print(
                    arm,
                    role,
                    url,
                    c[c.index("--worker-extension-cls") + 1],
                    cfg["kv_role"],
                )
        print("PASS offline only. 10 launches, three fixed histories and 64 W5 prompts")
        return
    # Stream the large shards so checking the exact checkpoint does not need
    # a 19 GB host allocation. The model README is not a runtime input.
    expected = read(HERE.parent / "checkpoint.json")["model"]
    verify(
        args.model, {k: v["sha256"] for k, v in expected.items() if k != "README.md"}
    )
    pinned(args.model, "model.sha256")
    vllm = Path(importlib.util.find_spec("vllm").origin).parent
    pinned(vllm, "vllm-source.sha256")
    names = gpu("--query-gpu=name", "--format=csv,noheader").splitlines()
    if len(names) != 2 or any("H100" not in n for n in names):
        raise ValueError("requires exactly two idle H100 devices")
    if gpu("--query-compute-apps=pid", "--format=csv,noheader").strip():
        raise RuntimeError("shared or busy GPU")
    if not args.out:
        raise ValueError("supply --out NEW_DIRECTORY on local SSD")
    args.out.mkdir(exist_ok=False, parents=True)
    save(
        args.out / "preflight.json",
        dict(
            code=CODE,
            pin=PIN,
            gpus=names,
            topology=gpu("topo", "-m"),
            python=sys.executable,
            mode=args.mode,
            transport=args.transport,
        ),
    )


def stop_all(procs):
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 65
    while time.monotonic() < deadline:
        active = False
        for p in procs:
            p.poll()
            try:
                os.killpg(p.pid, 0)
            except ProcessLookupError:
                continue
            active = True
        if not active:
            break
        time.sleep(0.3)
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=12)


async def run_arm(args, arm, tasks):
    import httpx
    from flows import Flow

    work = args.out / arm
    work.mkdir()
    procs = []
    expected = {}
    urls = {}
    results = {}
    save(work / "targets.json", {})
    try:
        for port in [args.port, args.port + 1, args.port + 100, args.port + 101]:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
        started = time.monotonic()
        for role in ("P", "D"):
            cmd, settings, url, reference = command(args, arm, role, work)
            save(work / (role + "-launch.json"), dict(argv=cmd, settings=settings))
            urls[role] = url
            expected[role] = reference
            with (work / (role + ".log")).open("xb") as f:
                p = subprocess.Popen(
                    cmd,
                    env={**os.environ, **settings},
                    cwd=work,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                procs.append(p)
        async with httpx.AsyncClient(
            timeout=240, trust_env=False, limits=httpx.Limits(keepalive_expiry=2)
        ) as client:
            pending = set(urls)
            while pending:
                if (
                    any(p.poll() is not None for p in procs)
                    or time.monotonic() - started > args.startup
                ):
                    raise RuntimeError(f"{arm} did not become ready, see {work}")
                for role in list(pending):
                    try:
                        if (
                            await client.get(urls[role] + "/health", timeout=2)
                        ).status_code == 200:
                            pending.remove(role)
                    except httpx.HTTPError:
                        pass
                if pending:
                    await asyncio.sleep(0.5)
            flow = Flow(client, urls, work, args.source)
            for role in urls:
                observed = await flow.rpc(role, "pd_inventory")
                save(work / (role + "-inventory.json"), observed)
                expected_scheduler = (
                    "RaceScheduler"
                    if arm == "lifecycle"
                    else expected[role]["scheduler"]
                )
                if observed.get("scheduler") != expected_scheduler:
                    raise ValueError(f"{arm} {role} unexpected scheduler")
                for key in (
                    "model",
                    "core_layers",
                    "native_transport",
                    "eager",
                    "degree",
                    "runner",
                    "passes",
                    "shared",
                    "role",
                    "dtype",
                    "prefix",
                    "blocks",
                    "extensible",
                    "groups",
                    "tokens",
                    "seqs",
                    "chunked",
                    "async_schedule",
                    "cache_views",
                    "padding",
                    "kv_connector",
                    "registration_regions",
                    "widths",
                    "graph_mode",
                    "piecewise",
                    "native_pw",
                ):
                    if observed.get(key) != expected[role][key]:
                        raise ValueError(
                            f"{arm} {role} effective configuration mismatch {key}"
                        )
            print(arm, "ready", round(time.monotonic() - started, 2), flush=True)
            if "cancel" in tasks:
                for mode in ("scheduler", "http"):
                    results[mode] = await flow.cancel(mode)
                    print(mode, results[mode]["status"], flush=True)
            if "logits" in tasks:
                for sample in read(HERE / "samples.json"):
                    if arm in sample["running"]:
                        await flow.divergence(arm, sample)
                        print(arm, sample["key"], "captured", flush=True)
            if "w5" in tasks:
                results["w5"] = await flow.w5()
    finally:
        stop_all(procs)
        save(
            work / "after.json",
            dict(
                codes=[p.returncode for p in procs],
                gpu=gpu("--query-compute-apps=pid", "--format=csv,noheader"),
            ),
        )
    if read(work / "after.json")["gpu"].strip():
        raise RuntimeError("GPU still in use, do not start another pair")
    return results


async def main(args):
    if args.mode == "compare":
        return analyze(args.out)
    preflight(args)
    if args.mode == "dry":
        return 0
    plan = {}
    if args.mode in ("cancel", "all"):
        plan["lifecycle"] = ["cancel"]
    if args.mode in ("logits", "all"):
        plan.update({arm: ["logits"] for arm in ("A", "G", "S", "F")})
    if args.mode in ("w5", "all"):
        plan.setdefault("F", []).append("w5")
    state = {"status": "INCOMPLETE"}
    try:
        for arm, tasks in plan.items():
            state[arm] = await run_arm(args, arm, tasks)
            save(args.out / "summary.json", state)
        statuses = [v["status"] for v in state.get("lifecycle", {}).values()]
        if args.mode in ("logits", "all"):
            results = analyze(args.out)
            statuses.append(("MATCHED", "BLOCKED", "FAIL")[results])
        for row in state.get("F", {}).get("w5", []):
            statuses.append(
                "FAIL"
                if row["failed"]
                else "RECORDED"
                if row["coverage"]
                else "BLOCKED"
            )
        state["status"] = (
            "FAIL"
            if "FAIL" in statuses
            else "BLOCKED"
            if "BLOCKED" in statuses
            else "CAPTURED"
        )
        return {"CAPTURED": 0, "BLOCKED": 1, "FAIL": 2}[state["status"]]
    except BaseException:
        state["status"] = "ERROR"
        state["traceback"] = traceback.format_exc()
        raise
    finally:
        save(args.out / "summary.json", state)


def analyze(root):
    results = [compare_case(root, s) for s in read(HERE / "samples.json")]
    save(root / "matched.json", results)
    print([(x["key"], x["status"]) for x in results])
    return max({"MATCHED": 0, "BLOCKED": 1, "FAIL": 2}[x["status"]] for x in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["dry", "w5", "cancel", "logits", "all", "compare"]
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/opt/rlt-runtime/models/inkling-mini-varloop"),
    )
    parser.add_argument("--port", type=int, default=23950)
    parser.add_argument("--startup", type=int, default=900)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--transport",
        choices=["ipc", "tcp"],
        default="ipc",
        help="Cancellation path only",
    )
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.model = args.model.resolve()
    if args.out:
        args.out = args.out.resolve()
    if args.mode != "dry" and not args.out:
        parser.error("--out is required")
    if not 1024 <= args.port <= 65434:
        parser.error("invalid base port")
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(143))
    sys.exit(asyncio.run(main(args)))
