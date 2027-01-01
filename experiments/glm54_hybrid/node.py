"""Rendezvous locally launched jobs and stop only this session's headless peer."""

import configparser
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("/models/GLM-5.4-Flash")
CONTROL, HCCL, RPC = 18231, 18232, 18233


def identity(mode, model=MODEL):
    meta = dict(mode=mode, revision=os.environ["PR3_SHA"], image=os.environ["PR3_IMAGE"])
    if mode in ("smoke", "snapshot"):
        for name in ("config.json", "model.safetensors.index.json", "quant_model_description.json"):
            meta[name] = hashlib.sha256((model / name).read_bytes()).hexdigest()
        if mode == "snapshot":
            meta.update(arm=os.environ["P18_ARM"], profile=os.environ["P18_PROFILE"])
            for name in ("tokenizer.json", "tokenizer_config.json"):
                if (model / name).is_file():
                    meta[name] = hashlib.sha256((model / name).read_bytes()).hexdigest()
        index = json.loads((model / "model.safetensors.index.json").read_text())
        sizes = [
            (name, (model / name).stat().st_size)
            for name in sorted(set(index["weight_map"].values()))
        ]
        if not sizes or any(size == 0 for _, size in sizes):
            raise ValueError("missing or empty weight shards")
        meta["shard_sizes"] = hashlib.sha256(json.dumps(sizes).encode()).hexdigest()
    return json.dumps(meta, sort_keys=True)


def expose_plugins():
    # Follow the existing offline harness. Workers inherit this checkout's entry points.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    plugins = Path.cwd() / "plugins"
    name, version = project["name"], project["version"]
    dist = plugins / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    entries = configparser.ConfigParser(interpolation=None)
    entries.read_dict(project["entry-points"])
    with (dist / "entry_points.txt").open("w") as handle:
        entries.write(handle)
    paths = [str(ROOT), str(plugins), os.getenv("PYTHONPATH")]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))


def save(name, payload):
    out = Path(name)
    tmp = out.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(out)


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError("child group needed forced cleanup") from None
        return True
    return False


def phase(store, rank, name, command, budget):
    """A follower runs headless until the leader finishes the offline requests."""
    mine, peer = f"{name}/{rank}", f"{name}/{1 - rank}"
    follower = name == "smoke" and rank == 1
    deadline = time.monotonic() + budget
    requested = False
    passed = False
    child = subprocess.Popen(command, start_new_session=True)
    try:
        while child.poll() is None:
            if Path("STOP").exists():
                raise RuntimeError(f"stop requested during {name}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"timeout during {name}")
            if store.check([peer]):
                if store.get(peer) != b"ok":
                    raise RuntimeError(f"peer failed during {name}")
                if follower:
                    requested = stop(child)
                    break
            time.sleep(1)
        if child.returncode and not (requested and child.returncode == -signal.SIGTERM):
            raise RuntimeError(f"{name} child exited {child.returncode}")
        store.set(mine, "ok")
        if store.get(peer) != b"ok":
            raise RuntimeError(f"peer failed during {name}")
        passed = True
    except BaseException:
        store.set(mine, "failed")
        raise
    finally:
        try:
            stop(child)
        finally:
            save(
                "phase.json",
                dict(name=name, planned_stop=requested, exit=child.returncode, passed=passed),
            )
    print(f"{name.upper()}_PASS node={rank}")


def main(head, rank, mode):
    from torch.distributed import TCPStore

    manifest = identity(mode)
    Path("identity.json").write_text(manifest + "\n")
    store = TCPStore(head, CONTROL, 2, rank == 0, timeout=timedelta(minutes=5))
    store.set(f"manifest/{rank}", manifest)
    if store.get(f"manifest/{1 - rank}").decode() != manifest:
        raise RuntimeError("node manifests differ, compare identity.json")
    # P16/P16.5 are independent. A model run must not relaunch the elastic agent.
    if mode == "link":
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=2",
            "--nproc-per-node=8",
            f"--node-rank={rank}",
            f"--master-addr={head}",
            f"--master-port={HCCL}",
            "--max-restarts=0",
            str(Path(__file__).with_name("link.py")),
        ]
        os.environ["OMP_NUM_THREADS"] = "1"
        phase(store, rank, "link", command, 420)
    if mode in ("smoke", "snapshot"):
        independent = os.getenv("P18_ARM") == "B"
        if mode == "snapshot":
            if __package__:
                from .workload import corpus_ready
            else:
                from workload import corpus_ready

            local = corpus_ready(os.getenv("P18_CORPUS"))
            store.set(f"corpus/{rank}", str(local))
            other = store.get(f"corpus/{1 - rank}") == b"True"
            if not (local and other):
                os.environ.pop("P18_CORPUS", None)
            store.set_timeout(timedelta(minutes=30))
        if os.getenv("P18_ARM") == "N":
            os.environ["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(ROOT), os.getenv("PYTHONPATH")))
            )
        else:
            expose_plugins()
        save("progress.json", {"phase": "launch", "node": rank})
        os.environ["OMP_NUM_THREADS"] = "128"
        module = "snapshot" if mode == "snapshot" else "engine"
        phase(
            store,
            rank,
            "independent" if independent else "smoke",
            [sys.executable, "-m", f"experiments.glm54_hybrid.{module}", head, str(rank)],
            10800 if mode == "snapshot" else 3600,
        )
        # One shared result, independent local health and exit reports.
        if rank == 0:
            store.set("summary", Path("feedback.json").read_bytes())
        else:
            save("feedback.json", json.loads(store.get("summary")))
    if rank == 0:
        store.get("peer_finished")
    else:
        store.set("peer_finished", "ok")
    print("SESSION_CLOSED", mode)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
