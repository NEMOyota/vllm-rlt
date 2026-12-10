"""Use the frozen qualification client and replay the same windows for each arm."""

import json
import sys
from pathlib import Path

ns = {}
for f in ("client-b.py", "workloads.py"):
    exec(compile(Path(f).read_bytes(), f, "exec"), ns)
root = Path(sys.argv[1])


def rpc(method, *args):
    return ns["post"]("/collective_rpc", json=dict(method=method, args=list(args)))["results"]


meta = rpc("qualification_config")
(root / "effective.json").write_text(json.dumps(meta))
budget, arm = root.name.split("-")
assert len(meta) == 2 and all(
    x["enabled"] == arm.startswith("C")
    and x["tp"] == 2
    and (budget != "fixed" or x["blocks"] == 3072)
    for x in meta
)
cases = [
    ("fixed", 1),
    ("fixed", 4),
    ("mixed", 8),
    ("dynamic", 16),
    ("dynamic", 32),
    ("dynamic", 64),
    ("dynamic", 128),
    ("azure", 8),
    ("azure", 16),
    ("azure", 32),
    ("azure", 64),
]


def window(case, c, rep):
    if case == "azure":
        return ns["public_trace"](c, rep)[0]
    if case == "fixed":
        return ns["burst"]("fixed" + str(rep), [ns["prompt"](i, 128) for i in range(c)], [32] * c)
    return ns["scenario"](c, rep)


for rep in (-1, 0, 1, 2):
    for case, c in cases:
        with (root / "windows.jsonl").open("a") as f:
            print(json.dumps(dict(rep=rep, case=case, c=c, requests=window(case, c, rep))), file=f)
rpc("audit", "route")
try:
    window("dynamic", 16, 0)
finally:
    rpc("audit", "off")
