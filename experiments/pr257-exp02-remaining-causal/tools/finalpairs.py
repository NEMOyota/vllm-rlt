import sys, json, subprocess
from pathlib import Path

r = Path(sys.argv[1])
n = int(sys.argv[2])
groups = {}
for f in sorted(
    r.glob(f"runs/natural-tp{n}-*/*/client-status.json"),
    key=lambda p: p.stat().st_mtime,
):
    s = json.load(open(f))
    a = json.load(open(f.parent / "argv.json"))
    if not (
        s["execution_source"].startswith("8388")
        and s.get("client_exit") == 0
        and "DEEP=1" in a
        and "TRACE_LAYER=1" in a
    ):
        continue
    groups[
        "large" if "EXACT_LARGE=1" in a else "padded" if "-C-" in str(f) else "small"
    ] = f.parent.name
for a, b in [("small", "padded"), ("small", "large"), ("padded", "large")]:
    if a in groups and b in groups:
        subprocess.run(
            ["bash", r / "pair.sh", r, str(n), groups[a], groups[b], a + "-" + b],
            check=True,
        )
