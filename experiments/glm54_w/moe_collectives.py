"""Read optional torch-npu communication.json exports after P15, also for older runs.

Count recorded collective operations, not kernel launches, links, or stage replays.
Transport counters and waits are sums within a rank, not critical-path durations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import ablation_plan as ap
from .npu_inventory import DEVICE_COUNT

RANKS = range(DEVICE_COUNT)
COLUMNS = ("ops", "transit_mb", "transit_ms", "wait_ms", "sync_ms", "mean_wait_ms")
TIMES = ("Transit Time(ms)", "Wait Time(ms)", "Synchronization Time(ms)")
COLLECTIVE = re.compile(
    r"^(?:hcom|hccl)?(allreduce|allgather|reducescatter|alltoall|broadcast|reduce|scatter)"
)


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _sum(values):
    # An incomplete transport or op must not silently lower an aggregate.
    values = list(values)
    return math.fsum(values) if values and None not in values else None


def rank_stats(data):
    """Read step -> collective -> operation, ignoring P2P and synthetic totals."""
    groups = defaultdict(list)
    for step, section in data.items():
        if not step.startswith("step"):
            continue
        for name, op in section.get("collective", {}).items():
            key = re.sub(r"[ _-]", "", name.lower().split("@", 1)[0])
            if key.startswith("total"):
                continue
            match = COLLECTIVE.match(key)
            kind = match[1] if match else "other"
            time = op.get("Communication Time Info", {})
            transports = op.get("Communication Bandwidth Info", {})
            mb = _sum(
                _number(link.get("Transit Size(MB)"))
                for mode, link in transports.items()
                if not mode.lower().startswith("total")
            )
            groups[kind].append([mb, *(_number(time.get(field)) for field in TIMES)])
    if not groups:
        raise ValueError("no_collectives")
    result = {}
    for kind, events in groups.items():
        size, transit, wait, sync = map(_sum, zip(*events))
        mean = wait / len(events) if wait is not None else None
        fields = (size, transit, wait, sync, mean)
        result[kind] = [len(events), *(round(x, 6) if x is not None else None for x in fields)]
    return result


def _window(folder, name, window):
    """Only pair verified ops timing windows. Full traces are for attribution."""
    rows = {}
    issues = {}
    failed = {str(k) for k in window.get("failed", {})}
    for rank in RANKS:
        if str(rank) in failed:
            issues[rank] = "rank_export"
            continue
        path = folder / "traces" / f"{name}_r{rank}_ops"
        files = list(path.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/communication.json"))
        if len(files) != 1:
            issues[rank] = "missing" if not files else "ambiguous"
            continue
        try:
            rows[rank] = rank_stats(json.loads(files[0].read_bytes()))
        except (OSError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
            issues[rank] = type(exc).__name__
    gaps = []
    if not window.get("shape") or window.get("status") != "EXPORTED":
        gaps.append("unverified_window")
    if issues:
        gaps.append("rank_data")
    kinds = sorted(set().union(*(r.keys() for r in rows.values())))
    by_rank = {k: [rows.get(i, {}).get(k) for i in RANKS] for k in kinds}
    if any(len({r[0] if r else None for r in values}) > 1 for values in by_rank.values()):
        gaps.append("rank_counts")
    return dict(shape=window.get("shape"), by_rank=by_rank, issues=issues, gaps=gaps)


def _compare(a, b):
    if a["gaps"] or b["gaps"]:
        return dict(gap="incomplete_window")
    if a["shape"] != b["shape"]:
        return dict(gap="different_shape")
    if a["by_rank"].keys() != b["by_rank"].keys():
        return dict(gap="different_collectives")
    # Pair ranks before taking the median. Never infer missing timings from full mode.
    deltas = {}
    for kind, left in a["by_rank"].items():
        right = b["by_rank"][kind]
        values = []
        for x, y in zip(zip(*left), zip(*right)):
            if None in x or None in y:
                values.append(None)
            else:
                values.append(round(median(v - u for u, v in zip(x, y)), 6))
        deltas[kind] = values
    return dict(delta_median=deltas)


def summarize(folder, profile):
    """Derive a small handoff from the published P15 layout without opening a device."""
    if profile.get("product") != ap.P15_PIN or profile.get("rank_order") != list(RANKS):
        raise ValueError("unexpected_p15_profile")
    result = dict(
        product=ap.P15_PIN, scope="ops_only", columns=COLUMNS, rank_order=list(RANKS), windows={}
    )
    for name in ("decode", "prefill"):
        arms = {}
        for key in ap.P15_ARMS:
            window = profile["arms"].get(key, {}).get("windows", {}).get(name, {})
            arms[key] = _window(folder / key / "run/rlt_tp8", name, window)
        pairs = {a + b: _compare(arms[a], arms[b]) for a, b in ap.P15_PAIRS}
        result["windows"][name] = dict(arms=arms, pairs=pairs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="abl.p15.* work directory on the host")
    root = parser.parse_args().work / "p15"
    profile = json.loads((root / "profile.json").read_bytes())
    print(json.dumps(summarize(root, profile), allow_nan=False, separators=(",", ":")))
