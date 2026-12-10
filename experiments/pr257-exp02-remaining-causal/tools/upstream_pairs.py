from pathlib import Path
import sys, subprocess, json

root = Path(sys.argv[1])
n = int(sys.argv[2])
groups = {}
for p in sorted(
    root.glob(f"runs/natural-tp{n}-*/*/client-status.json"),
    key=lambda x: x.stat().st_mtime,
):
    if json.load(open(p)).get("client_exit") != 0:
        continue
    d = p.parent
    argv = json.load(open(d / "argv.json"))
    source = json.load(open(p))["execution_source"]
    large = "EXACT_LARGE=1" in argv
    if "TRACE_LAYER=1" not in argv or "DEEP=1" not in argv:
        continue
    name = ("up-" if source.startswith("704326") else "") + (
        "large" if large else "padded" if "-C-" in str(d) else "small"
    )
    groups[name] = d.name
for a, b in [("up-small", "small"), ("up-large", "large"), ("up-small", "up-large")]:
    if a in groups and b in groups:
        subprocess.run(
            [
                "bash",
                root / "pair.sh",
                root,
                str(n),
                groups[a],
                groups[b],
                a + "-vs-" + b,
            ],
            check=True,
        )
