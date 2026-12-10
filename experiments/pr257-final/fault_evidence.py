"""Verify the archived real fault and recovery without replaying the failure."""

import argparse
import json
from pathlib import Path


def check(root):
    def load(path):
        return json.loads(path.read_text())

    p = root / "service/case"
    ranks = load(p / "effective-config.json")
    tp = len(ranks)
    if tp not in (2, 4) or sorted(r["rank"] for r in ranks) != list(range(tp)):
        raise ValueError("invalid rank set")
    if any(not r["enabled"] or "nccl" not in r["tp_backend"].lower() for r in ranks):
        raise ValueError("unqualified graph or wrong backend")
    peer = load(p / "fault-0-collective.json")
    inj = load(p / f"fault-{tp - 1}-injected.json")
    # A later queued stage can overwrite the historical rank-0 "selected" marker.
    # The bound and submitted records identify the exact replay seen by CUDA-GDB.
    plans = [load(p / f"fault-0-{phase}.json")["plan"] for phase in ("bound", "submitted")]
    plans.extend(load(p / f"fault-{i}-selected.json")["plan"] for i in range(1, tp))
    for rank in range(1, tp - 1):
        for phase in ("bound", "submitted"):
            mark = load(p / f"fault-{rank}-{phase}.json")
            if mark["ts"] > inj["ts"]:
                raise ValueError("peer submitted after injection")
            plans.append(mark["plan"])
    if not all(q == inj["plan"] == peer["plan"] for q in plans) or inj["ts"] < peer["sampled_at"]:
        raise ValueError("rank plans or ordering differ")
    if "Active" not in peer["active_kernel"] or "nccl" not in peer["active_kernel"].lower():
        raise ValueError("missing active peer NCCL kernel")
    if list(p.glob("fault-*-eager.json")):
        raise ValueError("rank took local eager fallback")
    engine = (root / "service/engine.log").read_text(errors="replace")
    if "Required TP graph replay failed" not in engine:
        raise ValueError("production failure missing")
    timeline = load(p / "timeline.json")
    exits = {e["pid"] for e in timeline if e["event"] == "process-exit"}
    if (
        not all(r["pid"] in exits for r in ranks)
        or timeline[-1]["event"] != "native-cleanup-gpu-idle"
    ):
        raise ValueError("missing worker exits or quiescence")
    recovery = root / "restart/case"
    restored = load(recovery / "effective-config.json")
    if len(restored) != tp or any(not r["enabled"] for r in restored):
        raise ValueError("bad restart configuration")
    for rank in range(tp):
        rows = load(recovery / f"recovered-r{rank}.json")
        for live, w in ((2, 2), (3, 4)):
            seen = {
                (e["op"], e["depth"])
                for e in rows
                if not e["prefill"]
                and e["live"] == live
                and e["physical"] == w
                and e["path"] == "graph"
                and (live == w or e["required"])
            }
            if {("prelude", 0), ("core", 0), ("core", 1), ("core", 2), ("coda", 2)} - seen:
                raise ValueError("missing post-restart path")
    return dict(
        tp=tp,
        fault_rank=tp - 1,
        kernel=peer["active_kernel"],
        after_fault_seconds=timeline[-1]["time"] - inj["ts"],
        idle_mib=timeline[-1]["memory_mib"],
        restart_seconds=load(recovery / "ready.json")["wall_s"],
        cleanup_warnings=[s for s in engine.splitlines() if "leaked " in s],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(check(p.parse_args().root), indent=2))
