"""Own exactly one loopback service, its workers and bounded diagnostics."""

import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import shutil
import sys
import time
import threading
import re
from plan import KIT, SPARSE, service_args, source, write
from preflight import idle
from validate import read, cost


def port_number():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpu_snapshot(gpus):
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            ",".join(gpus),
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    )


def owned_tree(proc):
    import psutil

    try:
        return psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def finish(proc, descendants):
    import psutil

    alive = []
    for p in descendants:
        with contextlib.suppress(psutil.NoSuchProcess):
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                alive.append(p)
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)
    for p in alive:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.terminate()
    _, remain = psutil.wait_procs(alive, timeout=5)
    for p in remain:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.kill()


def rpc(url, method, *args):
    import requests

    r = requests.post(
        url + "/collective_rpc", json=dict(method=method, args=args), timeout=60
    )
    r.raise_for_status()
    return r.json()["results"]


def live_config(url, data, job, opt):
    import requests

    ranks = rpc(url, "qualification_config")
    write(data / "effective-config.json", ranks)
    text = requests.get(url + "/metrics", timeout=10).text
    (data / "metrics-before.txt").write_text(text)
    capacity = re.search(r'kv_cache_size_tokens="(\d+)"', text)
    if not capacity:
        raise ValueError("effective logical KV capacity unavailable")
    cfg = job["arm"]
    for r in ranks:
        assert (
            r["async_scheduling"] == (job.get("kind") not in ("cancel", "sync"))
            and r["chunked"]
            and not r["prefix"]
            and r["spec"] == "None"
        )
        assert r["tp"] == job.get("tp", 2) and bool(r["plugin"]) == (cfg != "D")
        if cfg == "D" and r["source"] is not None:
            raise ValueError("native loaded RLT")
        if r["kv_dtype"] != "torch.bfloat16":
            raise ValueError("unexpected KV dtype")
        if cfg != "D":
            assert Path(r["source"]).is_relative_to(source(cfg))
        if job["gate"] == "performance" and cfg != "D":
            expected = (
                list(range(1, 129))
                if cfg == "B" or job.get("role") == "same-kv"
                else SPARSE
            )
            if r["inventory"] != expected:
                raise ValueError("incomplete effective graph inventory")
        if job.get("tp", 2) == 2 and r["enabled"] != (cfg == "C"):
            raise ValueError("unexpected TP padding flag")
    if {r["rank"] for r in ranks} != set(range(job.get("tp", 2))):
        raise ValueError("missing rank")
    geometry = [(r["blocks"], r["groups"]) for r in ranks]
    if not all(v == geometry[0] for v in geometry):
        raise ValueError("rank KV layouts differ")
    blocks, groups = geometry[0]
    if job["gate"] == "fail-stop" and any(
        "nccl" not in r["tp_backend"].lower() for r in ranks
    ):
        raise ValueError("TP device group is not NCCL")
    if (job["budget"] in ("fixed", "roomy") or job.get("kind") == "pressure") and any(
        r["extensible"] for r in ranks
    ):
        raise ValueError("fixed/tight pool is extensible")
    if int(capacity[1]) <= 0 or not groups:
        raise ValueError("missing effective cache geometry")
    if job["budget"] in ("fixed", "roomy") and blocks != (
        3072 if job["budget"] == "fixed" else opt.roomy_blocks
    ):
        raise ValueError("fixed block count differs")
    write(
        data / "capacity.json",
        dict(
            null_blocks_per_pool=1,
            null_block_source="pinned vLLM BlockPool constructor",
            logical_tokens=int(capacity[1]),
            physical_blocks=blocks,
            groups=groups,
        ),
    )
    return ranks


def watch(url, gpus, stop, path):
    import requests

    with path.open("a", buffering=1) as f:
        while not stop.is_set():
            try:
                text = requests.get(url + "/metrics", timeout=3).text
                metrics = [
                    l
                    for l in text.splitlines()
                    if l.startswith("vllm:")
                    and any(
                        s in l
                        for s in (
                            "num_requests_running",
                            "num_requests_waiting",
                            "num_preemptions",
                            "kv_cache_usage",
                            "cudagraph",
                            "graph_replay",
                            "eager_fallback",
                        )
                    )
                ]
                print(
                    json.dumps(
                        dict(ts=time.time(), gpu=gpu_snapshot(gpus), metrics=metrics)
                    ),
                    file=f,
                )
            except Exception as exc:
                print(json.dumps(dict(ts=time.time(), error=str(exc))), file=f)
            stop.wait(2)


def active_nccl_kernel(output):
    # CUDA-GDB's kernel table contains per-grid Status and Name. Ignore log messages
    # and completed/pending grids, including NCCL host library symbols.
    for line in output.splitlines():
        if (
            re.match(r"^\s*\*?\s*\d+\s+", line)
            and re.search(r"\bActive\b", line, re.I)
            and re.search(r"nccl(?:Dev)?Kernel", line, re.I)
        ):
            return line.strip()
    return None


def switch_sparse(url, data, mode, role):
    import requests

    # The isolated instance has one harness client. Pause after all its futures joined.
    response = requests.post(
        url + "/pause", params=dict(mode="wait", clear_cache="false"), timeout=90
    )
    response.raise_for_status()
    response = requests.get(url + "/metrics", timeout=10)
    response.raise_for_status()
    for metric in ("running", "waiting"):
        values = re.findall(
            r"^vllm:num_requests_" + metric + r"(?:\{[^}]*\})? ([^\s]+)",
            response.text,
            re.M,
        )
        if not values or any(float(v) != 0 for v in values):
            raise ValueError("shared sparse switch requires drained scheduler")
    before = rpc(url, "sparse_inventory")
    if role == "shared":
        if not before:
            raise ValueError("missing initial graph inventory")
        verify_switch(before, before, "C" if before[0]["enabled"] else "A")
    rpc(url, "switch_qualified_sparse", mode)
    after = rpc(url, "sparse_inventory")
    with (data / "switches.jsonl").open("a") as f:
        print(json.dumps(dict(mode=mode, before=before, after=after)), file=f)
    if role == "shared":
        verify_switch(before, after, mode)
    else:
        baseline = data / "dense-inventory.json"
        if not baseline.exists():
            write(baseline, before)
        dense = {r["rank"]: dict(zip(r["keys"], r["objects"])) for r in read(baseline)}
        if (
            sorted(r["rank"] for r in after) != [0, 1]
            or after[0]["keys"] != after[1]["keys"]
        ):
            raise ValueError("same-kv rank inventory mismatch")
        for r in after:
            items = dict(zip(r["keys"], r["objects"]))
            if (
                r["enabled"] != (mode == "C")
                or r["widths"] != (list(range(1, 129)) if mode == "B" else SPARSE)
                or any(dense[r["rank"]].get(k) != v for k, v in items.items())
                or (mode == "B" and items != dense[r["rank"]])
            ):
                raise ValueError("same-kv inventory mismatch")
    requests.post(url + "/resume", timeout=30).raise_for_status()


def verify_switch(before, after, mode):
    for sample in (before, after):
        if (
            sorted(r["rank"] for r in sample) != [0, 1]
            or len({r["enabled"] for r in sample}) != 1
        ):
            raise ValueError("divergent rank flags or missing rank")
        if sample[0]["keys"] != sample[1]["keys"] or any(
            r["widths"] != SPARSE or not r["keys"] for r in sample
        ):
            raise ValueError("inconsistent sparse inventory")
    if any(r["enabled"] != (mode == "C") for r in after):
        raise ValueError("switch did not take effect")

    def signature(rows):
        return sorted((r["rank"], r["widths"], r["keys"], r["objects"]) for r in rows)

    if signature(before) != signature(after):
        raise ValueError("switch changed captured graph objects")


def run(job, out, opt):
    import requests
    import psutil
    import preflight

    def window(url, wave, r, dest, timeout):
        subprocess.run(
            [
                sys.executable,
                KIT / "performance.py",
                url,
                wave,
                str(r),
                str(dest),
                str(timeout),
            ],
            check=True,
            timeout=timeout,
        )

    gpus = opt.gpus.split(",")[: job.get("tp", 2)]
    if job["gate"] == "preflight":
        preflight.run(out, gpus)
        return
    if job["gate"] == "fail-stop" and not shutil.which("cuda-gdb"):
        raise RuntimeError("UNCOVERED cuda-gdb required to observe the peer GPU kernel")
    idle(gpus)
    port = port_number()
    url = f"http://127.0.0.1:{port}"
    base_mem = [int(line.split(",")[1]) for line in gpu_snapshot(gpus).splitlines()]
    for restart in range(2 if job["gate"] == "fail-stop" else 1):
        cwd = out / ("restart" if restart else "service")
        cwd.mkdir()
        for file in (KIT / "history").iterdir():
            if file.is_file():
                (cwd / file.name).symlink_to(file)
        arm = "t2forced" if job.get("kind") == "forced" else "case"
        data = cwd / arm
        data.mkdir()
        (data / "endpoint").write_text(f"127.0.0.1:{port}")
        repo = source(job["arm"])
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                str(p) for p in (repo, KIT, KIT / "history") if p
            ),
            VLLM_PLUGINS="rlt" if repo else "",
            VLLM_SERVER_DEV_MODE="1",
            CUDA_VISIBLE_DEVICES=",".join(gpus),
            QUAL_DATA=str(data),
            QUAL_GATE=job["gate"],
            QUAL_JOB=json.dumps(job),
            QUAL_COST="1" if job["gate"] == "graph-cost" else "0",
            PHASEB_EVENTS="1" if job["gate"] == "graph-cost" else "0",
            PRESSURE_SECONDS="600",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TZ="UTC",
        )
        if job["gate"] == "fail-stop":
            env.update(
                NCCL_DEBUG="INFO",
                NCCL_DEBUG_SUBSYS="INIT,COLL",
                NCCL_DEBUG_FILE=str(data / "nccl-%h-%p.log"),
                TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
            )
        if restart:
            env["QUAL_RECOVERY"] = "1"
        argv = service_args(job, port, opt)
        write(cwd / "argv.json", argv)
        with (out / "commands.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        ts=time.time(),
                        argv=argv,
                        plugins=env["VLLM_PLUGINS"],
                        source=str(repo),
                    )
                ),
                file=f,
            )
        log = (cwd / "engine.log").open("w")
        ts = time.monotonic()
        proc = subprocess.Popen(
            argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env
        )
        children = []
        stop = threading.Event()
        sampler = None
        client = None
        try:
            while proc.poll() is None and time.monotonic() - ts < opt.startup_timeout:
                try:
                    if requests.get(url + "/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"service startup failed, exit={proc.poll()}")
            write(
                data / "ready.json",
                dict(wall_s=time.monotonic() - ts, ts=time.time(), port=port),
            )
            children = owned_tree(proc)
            ranks = live_config(url, data, job, opt)
            if job["gate"] == "performance":
                sampler = threading.Thread(
                    target=watch,
                    args=(url, gpus, stop, data / "telemetry.jsonl"),
                    daemon=True,
                )
                sampler.start()
                from budget import windows, forecast
                from pathlib import Path as EvidencePath

                context = read(out / "budget-context.json")
                previous = [(j, EvidencePath(p)) for j, p in context["completed"]]

                def update():
                    estimate = forecast(
                        context["jobs"], previous, opt.hourly_rate, (job, data)
                    )
                    write(data / "live-budget.json", estimate)
                    print(
                        "Remaining performance estimate",
                        estimate["remaining"],
                        flush=True,
                    )

                update()
                timings = {}
                active = None
                for mode, w, r in windows(job):
                    if job["role"] in ("shared", "same-kv") and active != mode:
                        switch_sparse(url, data, mode, job["role"])
                    active = mode
                    stem = f"{mode}-r{r}-{w}"
                    (data / f"{stem}-metrics-start.txt").write_text(
                        requests.get(url + "/metrics", timeout=5).text
                    )
                    window(url, w, r, data / f"{stem}.json", opt.test_timeout)
                    (data / f"{stem}-metrics-end.txt").write_text(
                        requests.get(url + "/metrics", timeout=5).text
                    )
                    timings[stem] = read(data / f"{stem}.json")["summary"]
                    write(data / "timed-windows.json", timings)
                    if r == 0:
                        update()
                for mode in job["modes"]:
                    if job["role"] in ("shared", "same-kv"):
                        switch_sparse(url, data, mode, job["role"])
                    w = job["diagnostic"]
                    rpc(url, "shadow_paths", True)
                    try:
                        window(
                            url,
                            w,
                            0,
                            data / f"diagnostic-{mode}-{w}.json",
                            opt.test_timeout,
                        )
                    finally:
                        hist = rpc(url, "shadow_paths", False)
                        write(data / f"paths-{mode}-{w}.json", hist)
                    if (
                        sorted(h["rank"] for h in hist) != [0, 1]
                        or not hist[0]["counts"]
                        or hist[0]["counts"] != hist[1]["counts"]
                    ):
                        raise ValueError(
                            "UNCOVERED or inconsistent diagnostic replay counts"
                        )
            else:
                if job["gate"] == "graph-cost":
                    with (data / "nvlink-before.txt").open("w") as f:
                        subprocess.run(
                            ["nvidia-smi", "nvlink", "-i", ",".join(gpus), "-gt", "d"],
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            timeout=10,
                        )
                client = subprocess.Popen(
                    [sys.executable, KIT / "diagnose.py", arm], cwd=cwd, env=env
                )
                if job["gate"] != "fail-stop" or restart:
                    if client.wait(opt.test_timeout):
                        raise RuntimeError(
                            read(data / "client-error.json")["reason"]
                            if (data / "client-error.json").exists()
                            else "diagnostic client failed"
                        )
                    if job["gate"] == "graph-cost":
                        with (data / "nvlink-after.txt").open("w") as f:
                            subprocess.run(
                                [
                                    "nvidia-smi",
                                    "nvlink",
                                    "-i",
                                    ",".join(gpus),
                                    "-gt",
                                    "d",
                                ],
                                stdout=f,
                                stderr=subprocess.STDOUT,
                                timeout=10,
                            )
                        cost(data)

                else:
                    end = time.monotonic() + min(opt.test_timeout, 180)
                    tracked = {p.pid: p for p in children}
                    for r in ranks:
                        tracked[r["pid"]] = psutil.Process(r["pid"])
                    timeline = []

                    def mark(label, **kw):
                        timeline.append(dict(event=label, time=time.time(), **kw))
                        write(data / "timeline.json", timeline)

                    mark("client-start")
                    samples = 0
                    sample_deadline = None
                    while time.monotonic() < end:
                        submitted = data / "fault-0-submitted.json"
                        proof = data / "fault-0-collective.json"
                        if submitted.exists() and not proof.exists():
                            record = read(submitted)
                            pid0 = next(r["pid"] for r in ranks if r["rank"] == 0)
                            if record["pid"] != pid0:
                                raise ValueError("incorrect replay process")
                            samples += 1
                            if sample_deadline is None:
                                sample_deadline = time.monotonic() + 45
                            capture = subprocess.run(
                                [
                                    "cuda-gdb",
                                    "-nx",
                                    "--batch",
                                    "-p",
                                    str(pid0),
                                    "-ex",
                                    "info cuda kernels",
                                    "-ex",
                                    "detach",
                                ],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True,
                                timeout=max(
                                    1, min(30, sample_deadline - time.monotonic())
                                ),
                            )
                            (data / f"peer-kernels-{samples}.txt").write_text(
                                capture.stdout
                            )
                            match = active_nccl_kernel(capture.stdout)
                            if (
                                not capture.returncode
                                and not match
                                and samples < 3
                                and time.monotonic() < sample_deadline
                            ):
                                time.sleep(0.25)
                                continue
                            if capture.returncode or not match:
                                raise ValueError(
                                    "UNCOVERED active NCCL kernel in target graph; inspect peer-kernels-*.txt"
                                )
                            write(
                                proof,
                                dict(
                                    **record,
                                    sampled_at=time.time(),
                                    active_kernel=match,
                                ),
                            )
                        for pid, p in list(tracked.items()):
                            try:
                                gone = (
                                    not p.is_running()
                                    or p.status() == psutil.STATUS_ZOMBIE
                                )
                            except psutil.NoSuchProcess:
                                gone = True
                            if gone:
                                mark("process-exit", pid=pid)
                                del tracked[pid]
                        if proc.poll() is not None and not tracked:
                            break
                        time.sleep(0.2)
                    else:
                        mark("native-shutdown-timeout", remaining=list(tracked))
                        for r in ranks:
                            if (
                                r["pid"] in tracked
                                and (data / f"fault-{r['rank']}-armed.json").exists()
                            ):
                                tracked[r["pid"]].send_signal(signal.SIGUSR2)
                        (data / "timeout-gpu.txt").write_text(gpu_snapshot(gpus))
                        (data / "processes.txt").write_text(
                            subprocess.check_output(
                                ["ps", "-eo", "pid,ppid,pgid,stat,wchan:32,comm"],
                                text=True,
                            )
                        )
                        for pid in tracked:
                            with contextlib.suppress(OSError):
                                (data / f"proc-stack-{pid}.txt").write_text(
                                    Path(f"/proc/{pid}/stack").read_text()
                                )
                        time.sleep(1)
                        raise RuntimeError(
                            "FAIL native shutdown timed out before external cleanup"
                        )
                    log.flush()
                    a = read(data / "fault-0-collective.json")
                    b = read(data / "fault-1-injected.json")
                    if (
                        a["plan"] != b["plan"]
                        or a["sampled_at"] > b["ts"]
                        or list(data.glob("fault-*-eager.json"))
                        or "Required TP graph replay failed"
                        not in (cwd / "engine.log").read_text(errors="replace")
                    ):
                        raise RuntimeError("missing production fail-stop evidence")
                    if client.wait(20) == 0:
                        raise ValueError("fault request unexpectedly succeeded")
                    idle(gpus)
                    after = [
                        int(line.split(",")[1])
                        for line in gpu_snapshot(gpus).splitlines()
                    ]
                    if any(end > start + 64 for start, end in zip(base_mem, after)):
                        raise ValueError("device memory not released")
                    mark("native-cleanup-gpu-idle", memory_mib=after)
        finally:
            if client and client.poll() is None:
                finish(client, owned_tree(client))
            stop.set()
            if sampler:
                sampler.join(8)
            finish(proc, children + owned_tree(proc))
            log.close()
        idle(gpus)
