"""Select the independent verification from the first observed operator boundary."""

import sys, json, subprocess
from pathlib import Path

root = Path(sys.argv[1])
n = 4
groups = {}
for p in sorted(
    root.glob("runs/natural-tp4-*/*/client-status.json"),
    key=lambda p: p.stat().st_mtime,
):
    s = json.load(open(p))
    v = json.load(open(p.parent / "argv.json"))
    if (
        s.get("client_exit") != 0
        or "TRACE_LAYER=1" not in v
        or not s["execution_source"].startswith("8388")
    ):
        continue
    groups[
        "large" if "EXACT_LARGE=1" in v else "padded" if "-C-" in str(p) else "small"
    ] = p.parent.name
for a, b in [("small", "padded"), ("small", "large"), ("padded", "large")]:
    if a in groups and b in groups:
        subprocess.run(
            ["bash", root / "pair.sh", root, "4", groups[a], groups[b], a + "-" + b],
            check=True,
        )
first = json.load(open(root / "export/tp4-sync-100/small-padded/first.json"))
if not first or not all(k in groups for k in ("small", "large", "padded")):
    sys.exit(0)
f = first[0]
if f["stage"] == 127 and f["op"] in ("conv2.reduced", "mlp.out", "conv3.reduced"):
    before, after = (
        ("o_proj.out", "conv2.reduced")
        if f["op"] == "conv2.reduced"
        else ("pre_moe_sum", "mlp.out")
    )
    arg = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        '"device=0,1,2,3"',
        "--shm-size=2g",
        "-e",
        "VLLM_PLUGINS=",
        "-e",
        "NCCL_DEBUG=TRACE",
        "-e",
        "NCCL_DEBUG_SUBSYS=INIT,TUNING,COLL,GRAPH",
        "-v",
        f"{root}:{root}",
        "-w",
        str(root),
        "--entrypoint",
        "torchrun",
        "inkling-plugin:phase-b-53dstg",
        "--standalone",
        "--nproc-per-node=4",
        "replay_sum.py",
        str(root),
        str(f["stage"]),
        str(f["layer"]),
        before,
        after,
        *[groups[k] for k in ("small", "large", "padded")],
    ]
    with (root / "tp4-collective.log").open("w") as fp:
        subprocess.run(
            arg, check=True, stdout=fp, stderr=subprocess.STDOUT, timeout=140
        )
