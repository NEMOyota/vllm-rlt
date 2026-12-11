"""Associate runtime JIT warnings with observed client windows at log resolution."""
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

root, dest = map(Path, sys.argv[1:])
offset = time.time() - time.perf_counter()
rows = []
for log in sorted(root.glob("serving/*/engine.log")):
    d = log.parent
    if not (d/"windows.jsonl").exists():
        continue
    year = datetime.fromtimestamp(float((d/"start").read_text()), timezone.utc).year
    intervals = []
    for line in (d/"windows.jsonl").read_text().splitlines():
        w = json.loads(line)
        requests = w["requests"]
        if requests:
            start = min(x["t0"] for x in requests) + offset
            end = max(x["arrives"][-1][0] for x in requests) + offset
            intervals.append((start,end,"warmup" if w["rep"]<0 else "formal",w["case"],w["c"]))
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"Worker_TP(\d+).*?WARNING (\d\d-\d\d \d\d:\d\d:\d\d).*?Triton kernel JIT compilation during inference: ([\w.]+)",line)
        if not m:
            continue
        ts = datetime.strptime(f"{year}-{m[2]}","%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        overlaps = [x for x in intervals if ts+1>=x[0] and ts<=x[1]]
        cls = "outside-client-window"
        if overlaps:
            cls = overlaps[0][2] if len(overlaps)==1 and overlaps[0][0]<=ts and ts+1<=overlaps[0][1] else "boundary-ambiguous"
        rows.append(dict(service=d.name,rank=int(m[1]),utc=m[2],kernel=m[3],classification=cls,overlapping=[x[2:] for x in overlaps]))
with (dest/"runtime-jit-events.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=["service","rank","utc","kernel","classification","overlapping"])
    w.writeheader();w.writerows(rows)
