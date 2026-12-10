"""Read a sealed client outcome, including the first sequential RTX reservations."""

import json
import re


def status(attempt):
    path = attempt / "client-status.json"
    if path.exists():
        return json.loads(path.read_text())
    root = attempt.parents[2]
    kind, rest = attempt.parent.name.split("-tp", 1)
    arm = rest.split("-")[1]
    for trace in root.glob("reservation-*/cases.log"):
        rc = trace.with_name("cases.exit")
        if not rc.exists():
            continue
        prefix = re.escape(str(root / "runs"))
        starts = [
            s
            for s in trace.read_text().splitlines()
            if re.fullmatch(prefix + r"/[^/]+/[0-9a-f]{8}", s)
        ]
        exits = rc.read_text().splitlines()
        if str(attempt) not in starts or len(starts) != len(exits):
            continue
        fields = exits[starts.index(str(attempt))].split()
        if fields[1:3] != [kind, arm]:
            continue
        return dict(
            client_exit=int(fields[0]),
            source=str(rc),
            proof="exact attempt path and ordered case identity in sequential reservation",
        )
    raise ValueError(f"no sealed client exit for {attempt}")
