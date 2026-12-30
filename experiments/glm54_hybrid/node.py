"""Rendezvous locally launched jobs and stop only this session's headless peer."""

import configparser
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("/models/GLM-5.4-Flash")
CONTROL, HCCL, RPC = 18231, 18232, 18233


def identity(mode, model=MODEL):
    meta = dict(mode=mode, revision=os.environ["PR3_SHA"], image=os.environ["PR3_IMAGE"])
    if mode == "smoke":
        for name in ("config.json", "model.safetensors.index.json", "quant_model_description.json"):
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
    import tomllib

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


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError("child group needed forced cleanup") from None


def phase(store, rank, name, command, budget):
    """A follower runs headless until the leader finishes the offline requests."""
    mine, peer = f"{name}/{rank}", f"{name}/{1 - rank}"
    follower = name == "smoke" and rank == 1
    deadline = time.monotonic() + budget
    child = subprocess.Popen(command, start_new_session=True)
    try:
        while child.poll() is None:
            if Path("STOP").exists() or time.monotonic() > deadline:
                raise RuntimeError(f"timeout or STOP during {name}")
            if store.check([peer]):
                if store.get(peer) != b"ok":
                    raise RuntimeError(f"peer failed during {name}")
                if follower:
                    stop(child)
                    break
            time.sleep(1)
        if child.returncode:
            raise RuntimeError(f"{name} child exited {child.returncode}")
        store.set(mine, "ok")
        if store.get(peer) != b"ok":
            raise RuntimeError(f"peer failed during {name}")
    except BaseException:
        store.set(mine, "failed")
        raise
    finally:
        stop(child)
    print(f"{name.upper()}_PASS node={rank}")


def main(head, rank, mode):
    from torch.distributed import TCPStore

    if mode == "p16":
        # Keep optional plugin imports and any NPU state outside the HCCL workers.
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("pd_probe.py"))],
                timeout=90,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print("PD_REVIEW", type(exc).__name__)
            Path("pd.json").write_text(json.dumps(dict(error=type(exc).__name__)))
        os.environ["P16_CHECK"] = "1"
    manifest = identity(mode)
    Path("identity.json").write_text(manifest + "\n")
    store = TCPStore(head, CONTROL, 2, rank == 0, timeout=timedelta(minutes=5))
    store.set(f"manifest/{rank}", manifest)
    if store.get(f"manifest/{1 - rank}").decode() != manifest:
        raise RuntimeError("node manifests differ, compare identity.json")
    if mode == "p16":
        store.set(f"cards/{rank}", Path("cards.local.json").read_bytes())
        Path("peer.local.json").write_bytes(store.get(f"cards/{1 - rank}"))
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
    if mode == "smoke":
        expose_plugins()
        os.environ["OMP_NUM_THREADS"] = "128"
        phase(
            store,
            rank,
            "smoke",
            [sys.executable, "-m", "experiments.glm54_hybrid.engine", head, str(rank)],
            2400,
        )
    if rank == 0:
        store.get("peer_finished")
    else:
        store.set("peer_finished", "ok")
    print("P16_WORKERS_DONE" if mode == "p16" else "PR3_DONE", mode)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
