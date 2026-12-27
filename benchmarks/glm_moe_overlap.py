"""Summarize device task overlap in an isolated MoE profiling window.

Read msprof task CSVs locally. Keep the per-device union of active intervals
so parallel streams, fused operators and duplicate rows cannot double count time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

_COMM = re.compile(r"hccl|hcom|all[ _-]?(?:to[ _-]?all|gather|reduce)|reduce[ _-]?scatter", re.I)
_COMPUTE = re.compile(r"ai[ _-]?(?:core|vector|cube)|vector[ _-]?core|aiv|aic(?:ore)?$", re.I)


def _column(headers: list[str], *names: str) -> str:
    clean = {
        re.sub(r"[\s_()\[\]]", "", field.lower()).replace("μ", "u").replace("µ", "u"): field
        for field in headers
    }
    for name in names:
        if name in clean:
            return clean[name]
    raise ValueError(f"Missing task CSV column {names[0]}")


def _stats(events: list[tuple[float, str, int, int]]) -> dict[str, float | int | None]:
    # Events are sorted once. Maintain the streams active on each kind of task.
    active: list[dict[str, int]] = [{}, {}]
    busy = [0.0, 0.0]
    overlap = last = 0.0
    for t, stream, kind, change in sorted(events):
        dt = t - last
        for k in (0, 1):
            if active[k]:
                busy[k] += dt
        if all(active) and (
            len(active[0]) > 1
            or len(active[1]) > 1
            or next(iter(active[0])) != next(iter(active[1]))
        ):
            overlap += dt
        streams = active[kind]
        streams[stream] = streams.get(stream, 0) + change
        if not streams[stream]:
            del streams[stream]
        last = t
    return {
        "tasks": len(events) // 2,
        "communication_us": round(busy[0], 3),
        "compute_us": round(busy[1], 3),
        "cross_stream_us": round(overlap, 3),
        "communication_overlap_fraction": round(overlap / busy[0], 6)
        if busy[0] and busy[1]
        else None,
    }


def summarize(path: Path, *, start: float | None = None, end: float | None = None) -> dict:
    bounds = [v for v in (start, end) if v is not None]
    if any(not math.isfinite(v) for v in bounds) or (len(bounds) == 2 and bounds[0] >= bounds[1]):
        raise ValueError("Invalid profiling window")
    events = defaultdict(list)
    ignored = malformed = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or ())
        device = _column(fields, "deviceid", "device")
        stream = _column(fields, "streamid", "stream")
        name = _column(fields, "taskname", "opname", "name")
        kind = _column(fields, "tasktype", "type")
        begin = _column(fields, "starttimeus", "startus", "taskstarttimeus")
        duration = _column(fields, "durationus", "taskdurationus")
        for row in reader:
            try:
                op = row[kind].strip()
                key, lane = row[device].strip(), row[stream].strip()
                t0, dt = float(row[begin]), float(row[duration])
                t1 = t0 + dt
                if not key or not lane or not math.isfinite(t0) or not math.isfinite(t1) or dt <= 0:
                    raise ValueError
                comm = bool(_COMM.search(row[name]) or _COMM.search(op))
            except (ValueError, TypeError, AttributeError):
                malformed += 1
                continue
            if not (comm or _COMPUTE.search(op)):
                ignored += 1
                continue
            if start is not None:
                t0 = max(start, t0)
            if end is not None:
                t1 = min(end, t1)
            if t1 > t0:
                events[key].extend(((t0, lane, int(not comm), 1), (t1, lane, int(not comm), -1)))
    return {
        "scope": "task_window",
        "devices": {device_id: _stats(rows) for device_id, rows in sorted(events.items())},
        "ignored": ignored,
        "malformed": malformed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("--start-us", type=float)
    parser.add_argument("--end-us", type=float)
    args = parser.parse_args()
    print(json.dumps(summarize(args.tasks, start=args.start_us, end=args.end_us)))


if __name__ == "__main__":
    main()
