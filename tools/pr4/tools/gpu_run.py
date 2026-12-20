"""One dated case at a time. No production source edits and no shared result files."""

import argparse
import json
import signal
import subprocess as sp
import time
from pathlib import Path

import requests
from client import dump, execute, rpc


def command(*args):
    return sp.check_output(args, text=True, timeout=75).strip()


def events(c):
    return command("docker", "inspect", "-f", "{{.State.Running}}", c) == "true"


def serving_args(conf):
    tp = len(conf["devices"].split(","))
    family = conf["family"]
    nmax = conf.get("nmax", 8)
    capacity = conf.get("capacity", 1024 if tp > 1 else 104)
    limit = conf.get("maxlen", 640 if tp > 1 else 96)
    chunk = conf.get("chunk", 256)
    sizes = conf.get("sizes", [1, 2, 4, 8])
    pieces = conf.get("pieces", [8, 16, 32, 64, 128, 256])
    graph = dict(
        mode=0,
        cudagraph_mode=conf.get("graph", "FULL_AND_PIECEWISE"),
        use_breakable_cudagraph=True,
        prefill_cudagraph_capture_token_sizes=pieces,
        decode_cudagraph_capture_request_sizes=sizes,
    )
    dims = conf.get("depth", 3)
    srv = [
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
        str(limit),
        "--max-num-seqs",
        str(nmax),
        "--max-num-batched-tokens",
        str(chunk),
        "--gpu-memory-utilization",
        "0.90",
        "--no-enable-extensible-kv-cache",
        "--num-gpu-blocks-override",
        str(capacity),
        "--kv-cache-memory-bytes",
        str(4000000000 if tp > 1 else 300000000),
        "--hf-overrides",
        json.dumps({"text_config": {"loop_num_passes": dims, "loop_share_cache": False}}),
        "--enable-prefix-caching" if conf.get("prefix") else "--no-enable-prefix-caching",
        "--async-scheduling" if conf.get("async") else "--no-async-scheduling",
        "--enable-chunked-prefill" if conf.get("chunked", True) else "--no-enable-chunked-prefill",
        "--worker-extension-cls",
        "qualified_worker.Worker",
    ]
    if family == "fixed":
        assert dims == 3
        at = srv.index("--hf-overrides")
        del srv[at : at + 2]
    if conf.get("watch_scheduler", True):
        srv += [
            "--scheduler-cls",
            "qualified_sched.Async" if conf.get("async") else "qualified_sched.Sync",
        ]
    if conf.get("eager"):
        srv += ["--enforce-eager"]
    else:
        srv += ["--compilation-config", json.dumps(graph)]
    srv += conf.get("extra", [])
    return srv, graph, capacity, sizes, pieces, dims


def launch(conf):
    tp = len(conf["devices"].split(","))
    source = conf["revision"]
    model = conf["model"]
    family = conf["family"]
    root = Path(conf["root"]).resolve()
    label = conf["id"]
    out = root / "runs" / label
    out.mkdir(exist_ok=False)
    data = out / "data"
    data.mkdir()
    dump(out / "config.json", conf)
    src = root / "versions" / source
    assert (src / "REVISION").read_text().strip() == source
    assert (Path(model) / "config.json").is_file()
    profile = conf["profile"]
    srv, graph, capacity, sizes, pieces, dims = serving_args(conf)
    container = "r257g-" + root.name.split(".")[-1].lower() + "-" + label
    image = conf.get("image", "inkling-plugin:phase-b-53dstg")
    argv = [
        "docker",
        "run",
        "-d",
        "--name",
        container,
        "--gpus",
        f'"device={conf["devices"]}"',
        "--shm-size=8g",
        "-p",
        "127.0.0.1::8000",
        "-v",
        f"{src}:/src:ro",
        "-v",
        f"{model}:/model:ro",
        "-v",
        f"{conf['tools']}:/tools:ro",
        "-v",
        f"{data}:/data",
        "-v",
        f"{root}/cache:/cache",
        "-v",
        f"{root}/kernel-cache/flashinfer:/root/.cache/flashinfer",
        "-v",
        f"{root}/kernel-cache/.humming:/root/.humming",
        "-v",
        f"{root}/triton:/triton",
        "-e",
        "TRITON_CACHE_DIR=/triton",
        "-e",
        "XDG_CACHE_HOME=/cache",
        "-e",
        "QUAL_DATA=/data",
        "-e",
        "VLLM_PLUGINS=rlt",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "PYTHONPATH=/src:/tools",
        "-e",
        "RLT_CASE=" + profile,
        image,
        *srv,
    ]
    dump(out / "argv.json", argv)
    dump(out / "serve.json", srv)
    print(time.ctime(), label, profile, source[:9], conf["devices"], flush=True)
    status = dict(
        started=time.time(),
        label=label,
        revision=source,
        image=command("docker", "image", "inspect", image, "-f", "{{.Id}}"),
    )
    created = False
    try:
        cid = command(*argv)
        created = True
        status["cid"] = cid
        url = "http://" + command("docker", "port", container, "8000/tcp").splitlines()[0]
        (out / "endpoint").write_text(url)
        for _ in range(560):
            if not events(container):
                raise RuntimeError("Service failed before startup")
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Service readiness")
        status["ready"] = time.time()
        ranks = rpc(url, "qualify_info")
        dump(data / "ranks.json", ranks)
        assert sorted(r["rank"] for r in ranks) == list(range(tp))
        for r in ranks:
            assert (
                r["source"].startswith("/src/")
                and r["tp"] == tp
                and r["npasses"] == dims
                and r["blocks"] == capacity
            )
            assert not r["share"] and r["varloop"] == (family == "var")
            assert r["async_sched"] == bool(conf.get("async"))
            if conf.get("expect_padding", tp > 1 and not conf.get("eager")):
                assert r["joined"], r["rank"]
                if graph["cudagraph_mode"] == "FULL_AND_PIECEWISE":
                    assert r["full"] == conf.get("expected_full", sizes) and r["piece"] == conf.get(
                        "expected_piece", pieces
                    ), (r["full"], r["piece"])
            else:
                assert not r["joined"]
            assert all(h for _, _, _, h in r["graphs"])
        print(
            "ready",
            label,
            round(status["ready"] - status["started"], 2),
            ranks[0]["full"],
            ranks[0]["piece"],
            ranks[0]["graph_count"],
            flush=True,
        )
        execute(url, data, conf)
        if profile != "fault":
            after = rpc(url, "qualify_info")
            dump(data / "ranks-after.json", after)
            assert [r["graphs"] for r in ranks] == [r["graphs"] for r in after]
            assert requests.get(url + "/health", timeout=5).ok
        else:
            for _ in range(35):
                if not events(container):
                    break
                time.sleep(1)
            else:
                raise TimeoutError("Worker loss was not propagated to server")
            status["exit_seen"] = time.time()
        status["requests_finished"] = True
    except BaseException as exc:
        status["error"] = repr(exc)
        raise
    finally:
        status["ended"] = time.time()
        dump(out / "status.json", status)
        if created:
            try:
                with (out / "engine.log").open("w") as f:
                    sp.run(["docker", "logs", "-t", cid], stdout=f, stderr=f, timeout=60)
            finally:
                sp.run(
                    ["docker", "rm", "-f", cid],
                    stdout=sp.DEVNULL,
                    check=True,
                    timeout=90,
                )
        print("end", label, status.get("error", "client completed"), flush=True)


if __name__ == "__main__":

    def terminate(signum, frame):
        raise InterruptedError(signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    p = argparse.ArgumentParser()
    p.add_argument("conf")
    args = p.parse_args()
    launch(json.loads(Path(args.conf).read_text()))
