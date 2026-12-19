"""Print an archived server command for review. No model or server is started."""

import argparse
import json
import shlex
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("arm", choices=list("ABCDEF") + ["G1", "G2", "G3"])
p.add_argument("--model", required=True, help="Local Inkling-2 Mini VarLoop checkpoint")
p.add_argument("--port", type=int, default=8000)
a = p.parse_args()
if not 1 <= a.port <= 65535:
    p.error("Choose a port from 1 to 65535")
path = Path(__file__).resolve().parents[1] / "data/tp2/plan.json"
rows = json.loads(path.read_text())["services"]
item = next(r for r in rows if r["config"]["label"] == "main-" + a.arm)
cmd = item["command"].copy()
cmd[cmd.index("serve") + 1] = a.model
cmd[cmd.index("--port") + 1] = str(a.port)
print("# Source revision", item["config"]["revision"])
print(shlex.join(["python", *cmd]))
