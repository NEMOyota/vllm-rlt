"""One container supervisor per host, with direct child ranks and no elastic agent."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

from p165_bench import LOCAL, WORLD, save


def states(node):
    result = []
    for rank in range(node * LOCAL, (node + 1) * LOCAL):
        file = Path(f"rank-{rank}.json")
        result.append(json.loads(file.read_text()) if file.exists() else {"phase": "starting"})
    return result


def reap(children):
    """Signal only workers started by this invocation."""
    for child in children:
        if child.poll() is None:
            child.terminate()
    deadline = time.monotonic() + 15
    for child in children:
        try:
            child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)


def supervise(store, node, cmd, environment):
    children = []
    good = False
    reason = None
    previous = None
    last_log = last_change = time.monotonic()
    try:
        for lane in range(LOCAL):
            rank = node * LOCAL + lane
            env = dict(environment, RANK=str(rank), LOCAL_RANK=str(lane), GROUP_RANK=str(node))
            with Path(f"worker-{rank}.log").open("w") as log:
                children.append(
                    subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                )
        while True:
            codes = [child.poll() for child in children]
            if any(rc not in (0, None) for rc in codes):
                raise RuntimeError("worker_exit")
            if Path("STOP").exists():
                raise RuntimeError("stop")
            if store.check([f"abort/{1 - node}"]):
                raise RuntimeError("peer_failed")
            current = states(node)
            if all(rc == 0 for rc in codes):
                if not all(s.get("complete") and s["phase"] == "destroyed" for s in current):
                    raise RuntimeError("missing_completion")
                good = True
                break
            now = time.monotonic()
            if current != previous:
                last_change = now
                previous = current
            teardown = all(s.get("complete") for s in current)
            if now - last_change > (90 if teardown else 360):
                raise RuntimeError("teardown_timeout" if teardown else "no_progress")
            if now - last_log >= 15:
                print("HEARTBEAT", node, current[0], "active", codes.count(None), flush=True)
                last_log = now
            time.sleep(0.25)
    except BaseException as exc:
        reason = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        raise
    finally:
        if not good:
            try:
                store.set(f"abort/{node}", "1")
            except (RuntimeError, OSError):
                print("Peer control channel closed", flush=True)
            finally:
                reap(children)
        save(
            Path("children.json"),
            {"exit": [p.returncode for p in children], "ok": good, "reason": reason},
        )


def main(head, node, control=18231, port=18232, cmd=None):
    from torch.distributed import TCPStore

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    store = TCPStore(head, control, 2, node == 0, timeout=timedelta(minutes=5))
    spec = json.dumps([os.environ["P165_SHA"], os.environ["P165_IMAGE"]]).encode()
    store.set(f"spec/{node}", spec)
    if store.get(f"spec/{1 - node}") != spec:
        raise RuntimeError("script or container image differs across hosts")
    env = dict(
        os.environ,
        MASTER_ADDR=head,
        MASTER_PORT=str(port),
        WORLD_SIZE=str(WORLD),
        LOCAL_WORLD_SIZE=str(LOCAL),
    )
    env.pop("TORCHELASTIC_USE_AGENT_STORE", None)
    print("START", node, flush=True)
    supervise(store, node, cmd or [sys.executable, "-B", "p165_bench.py"], env)
    store.set(f"done/{node}", "ok")
    # Node zero owns this control store and must outlive the last peer read.
    if node == 1:
        store.get("done/0")
        store.set("ack", "ok")
    else:
        store.get("done/1")
        store.get("ack")
    print("WORKERS_CLOSED", node, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
