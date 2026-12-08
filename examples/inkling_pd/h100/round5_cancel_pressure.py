"""Exercise scheduler cancellation during a real native READ under same-host load."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import patch

import run  # noqa: F401  # sets up the pinned example modules

# isort: split
import bench
from check import wait_for_idle
from qualification import audit_lifecycle, preflight, services
from qualification_cases import Unobserved, cancel_inflight, entries
from round4_registration import snapshot
from round5_cancel import windows


def pressure_attempt(p, d, root, out, background, length):
    release = Barrier(background + 1, timeout=180)
    lock = Lock()
    ready = set()
    generate = bench.generate

    def aligned(endpoint, prompt, count, params, times, tokens, **kwargs):
        value = generate(endpoint, prompt, count, params, times, tokens, **kwargs)
        if endpoint == p and params and count == 1:
            # Only the initial wave. Successor/cleanup calls must not wait again.
            with lock:
                ticket = params["rlt_pd_ticket"]
                first = len(ready) < background + 1 and ticket not in ready
                if first:
                    ready.add(ticket)
            if first:
                if len(tokens) != 1:
                    raise ValueError("producer did not export first token")
                release.wait()
        return value

    with patch.object(bench, "generate", aligned), ThreadPoolExecutor(background + 1) as pool:
        jobs = [
            pool.submit(
                bench.run_one,
                p,
                d,
                root,
                "pd",
                [100 + (j * 17 + i * 113) % 10000 for j in range(length)],
                2,
                i,
                tp=1,
                backend="nixl",
            )
            for i in range(background)
        ]
        status = "OBSERVED"
        reason = None
        try:
            cancel_inflight(p, d, root, out, length)
        except Unobserved as exc:
            status = "NOT_EXERCISED"
            reason = str(exc)
        clients = [j.result() for j in jobs]
    return dict(
        status=status,
        reason=reason,
        length=length,
        background=background,
        tickets=[r["ticket"] for r in clients],
        background_outputs=[r["tokens"] for r in clients],
    )


def run_pressure(out, port):
    identity = preflight()
    out.mkdir(parents=True, exist_ok=False)
    (out / "environment.json").write_text(json.dumps(identity))
    args = SimpleNamespace(port=port, diag_bytes=8 << 30, fixed_bytes=8 << 30)
    trials = []
    with services("D", out, args, "life") as (p, d, root):
        snapshot(p, d)
        for background in (1, 3):
            for marker in ("arm-cancel", "native-proc", "client-closed"):
                (root / marker).unlink(missing_ok=True)
            result = pressure_attempt(p, d, root, out, background, 4096)
            wait_for_idle([p, d])
            after = snapshot(p, d)
            result["resources_after"] = after
            trials.append(result)
            (out / "pressure.json").write_text(json.dumps(trials, indent=2))
            if result["status"] == "OBSERVED":
                events = entries(out)
                audit_lifecycle(events)
                tag = (root / "arm-cancel").read_text()
                (abort,) = [
                    r
                    for r in events
                    if r["event"] == "finish_request"
                    and tag in r["rid"]
                    and r["status"] == "FINISHED_ABORTED"
                ]
                target = [
                    r for r in events if r.get("rid") == abort["rid"] and r["role"] == "decode"
                ]
                (window,) = windows(target)
                if window["outcome"] != "OVERLAP_OBSERVED":
                    raise Unobserved("no confirmed post-acceptance PROC on the target handle")
                (out / "target-window.json").write_text(json.dumps(window, indent=2))
                (out / "status.json").write_text(json.dumps(dict(status="CANCEL_PASS")))
                return
    (out / "status.json").write_text(
        json.dumps(dict(status="BLOCKED", reason="no accepted cancel with native READ active"))
    )
    raise Unobserved("real overlap not observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=19780)
    args = parser.parse_args()
    run_pressure(args.out.resolve(), args.port)
