"""Run only on an already provisioned Linux machine with the restored environment."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

import attribution
import measure
import requests
import startup

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = json.loads((HERE / "pins.json").read_text())
sys.path.insert(0, str(ROOT / "tools"))


def verify_tree(kind):
    src = ROOT / "versions" / PINS[kind]
    assert (src / "REVISION").read_text().strip() == PINS[kind]
    for line in (ROOT / "plans" / (PINS[kind] + ".sha256")).read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        assert hashlib.sha256((src / name).read_bytes()).hexdigest() == sha, name
    return src


def command(c, port):
    from gpu_run import serving_args

    argv = serving_args(c)[0][1:]
    argv[1] = c["model"]
    if c["profile"] == "performance":
        i = argv.index("--worker-extension-cls")
        del argv[i : i + 2]
        if c["id"] == "native":
            i = argv.index("--compilation-config")
            del argv[i : i + 2]
    if c.get("trace_c1"):
        argv[argv.index("--scheduler-cls")+1] = "c1clock.Async"
        argv[argv.index("--worker-extension-cls")+1] = "c1worker.Worker"
    module = "vllm.entrypoints.cli.main" if c["id"] == "native" else "vllm_rlt.entrypoints.cli"
    return [
        sys.executable,
        "-m",
        module,
        *argv,
        "--distributed-executor-backend",
        c.get("executor", "mp"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def idle(devices, wait=0):
    deadline = time.monotonic() + wait
    while True:
        active = sp.check_output(
            [
                "nvidia-smi",
                "-i",
                devices,
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if not active:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"devices already in use: {active}")
        time.sleep(1)


def preflight(args, jobs):
    assert __debug__
    for j in jobs:
        if j['id']!='native':
            verify_tree(source_kind(j))
        argv=command(j, 0)
        hooks=("--worker-extension-cls" in argv,"--scheduler-cls" in argv)
        assert hooks==((False,False) if j["profile"]=="performance" else (True,True))
    assert sys.version_info >= (3, 11)
    for m in {c["model"] for c in jobs}:
        model = Path(m)
        assert (
            model.is_absolute()
            and (model / "config.json").is_file()
            and list(model.glob("*.safetensors"))
        ), model
    lib = Path(importlib.util.find_spec("vllm").origin).parent
    for rel, sha in PINS["pinned"].items():
        if hashlib.sha256((lib / rel).read_bytes()).hexdigest() != sha:
            raise RuntimeError("incompatible vLLM source: " + rel)
    idle(args.devices)
    gpu = sp.check_output(
        [
            "nvidia-smi",
            "-i",
            args.devices,
            "--query-gpu=index,name,uuid,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if len(gpu.splitlines()) != args.tp or any("H100" not in row for row in gpu.splitlines()):
        raise RuntimeError("expected H100 GPUs")
    return gpu


def source_kind(c):
    if c["id"] == "native":
        if c["revision"] != PINS["vllm"]:
            raise ValueError("native service must use the vLLM revision")
        return "native"
    for name in ("base", "p1","p2","p3","combo","stack"):
        if c["revision"] == PINS[name]:
            return name
    raise ValueError("unexpected RLT revision")


def environment(c, folder, data):
    env = os.environ.copy()
    kind = source_kind(c)
    env.update(
        CUDA_VISIBLE_DEVICES=c["devices"],
        HF_HUB_OFFLINE="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for key in (
        "PYTHONPATH",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_PLUGINS",
        "QUAL_DATA",
        "RLT_CASE",
    ):
        env.pop(key, None)
    env["VLLM_PLUGINS"] = "" if kind == "native" else "rlt"
    if kind != "native":
        src = verify_tree(kind)
        paths = [src]
        # A missing editable install can lose the plugin after SSD restore.
        # Provide metadata only inside this run, never edit the venv.
        from importlib.metadata import entry_points

        entries = tuple(entry_points(group="vllm.general_plugins", name="rlt"))
        if entries:
            assert len(entries) == 1 and entries[0].value == "vllm_rlt.plugin:register"
        else:
            dist = folder / "rlt_local-0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: rlt-local\nVersion: 0\n")
            (dist / "entry_points.txt").write_text(
                "[vllm.general_plugins]\nrlt = vllm_rlt.plugin:register\n"
            )
            paths.append(folder)
        if c["profile"] != "performance":
            paths.append(ROOT / "tools")
            env.update(VLLM_SERVER_DEV_MODE="1", QUAL_DATA=str(data), RLT_CASE=c["profile"])
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        check = """import importlib.util, importlib.metadata as m,sys
from pathlib import Path
s=Path(importlib.util.find_spec('vllm_rlt').origin).resolve()
assert s.is_relative_to(Path(sys.argv[1]).resolve()),s
eps=tuple(m.entry_points(group='vllm.general_plugins',name='rlt'))
assert len(eps)==1 and eps[0].value=='vllm_rlt.plugin:register'
"""
        sp.run(
            [sys.executable, "-c", check, str(src)],
            cwd=folder,
            env=env,
            check=True,
            timeout=60,
        )
    return env


@contextlib.contextmanager
def server(c, folder, data, status):
    env = environment(c, folder, data)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = command(c, port)
    if c.get("torch_profile"):
        assert c['profile']=='audit'
        argv += ["--profiler-config",json.dumps(dict(profiler='torch',torch_profiler_dir=str(folder/'profile'),
                 torch_profiler_with_stack=False,torch_profiler_use_gzip=True,ignore_frontend=True,
                 torch_profiler_record_shapes=False,torch_profiler_with_memory=False,
                 torch_profiler_dump_cuda_time_total=False))]
    (folder / "command.json").write_text(json.dumps(argv, indent=1))
    with (folder / "engine.log").open("wb") as log:
        status["started"] = time.time()
        proc = sp.Popen(
            argv,
            cwd=folder,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=sp.STDOUT,
        )
        try:
            end = time.monotonic() + 700
            while time.monotonic() < end:
                if proc.poll() is not None:
                    raise RuntimeError("service exited during startup")
                try:
                    if requests.get(url + "/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("readiness over 700s")
            status["ready"] = time.time()
            print(
                c["id"],
                "ready in",
                round(status["ready"] - status["started"], 2),
                "s",
                flush=True,
            )
            log.flush()
            startup.save_startup(c, folder, status)
            startup.gpu_snapshot(c["devices"], folder, "ready")
            yield url
            startup.gpu_snapshot(c["devices"], folder, "after")
            if not requests.get(url + "/health", timeout=5).ok:
                raise RuntimeError("service health after test")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=50)
            except sp.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                with contextlib.suppress(sp.TimeoutExpired):
                    proc.wait(timeout=10)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=20)
            status["exit"] = proc.returncode
