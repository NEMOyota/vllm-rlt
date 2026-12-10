import json, sys, csv, hashlib
from pathlib import Path

root = Path(sys.argv[1])
n = int(sys.argv[2])
dest = root / f"export/tp{n}-sync-100"
dest.mkdir(parents=True, exist_ok=True)
runs = []
for d in root.glob(f"runs/natural-tp{n}-*/*/data"):
    s = d / "stages-0.jsonl"
    cfg = json.load(open(d.parent / "argv.json"))
    status = d.parent / "client-status.json"
    if not status.exists():
        continue
    client = json.load(open(status))
    cs = [json.loads(l) for l in s.read_text().splitlines()] if s.exists() else []
    role = (
        "padded" if "-C-" in str(d) else "large" if "EXACT_LARGE=1" in cfg else "small"
    )
    runs.append(
        dict(
            id=d.parent.name,
            role=role,
            source=client["execution_source"],
            probed="TRACE_LAYER=1" in cfg,
            deep="DEEP=1" in cfg,
            blocks=int(cfg[cfg.index("--num-gpu-blocks-override") + 1]),
            exit=client.get("client_exit"),
            errors=[f.read_text()[-1000:] for f in d.glob("error-0.txt")],
            stages=len(cs),
            start=cs[0] if cs else None,
            path=str(d),
            command=cfg,
        )
    )
(dest / "runs.json").write_text(json.dumps(runs, indent=2))
from collections import defaultdict

groups = defaultdict(list)
isol = {}
for r in runs:
    if r["exit"] != 0 or not r["stages"]:
        continue
    d = Path(r["path"])
    hs = []
    ss = []
    for rank in range(n):
        seq = [
            json.loads(l) for l in (d / f"stages-{rank}.jsonl").read_text().splitlines()
        ]
        hs.append([s.get("output_hash") for s in seq])
        s = seq[0]
        ss.append(
            dict(
                outside=s["outside_writes"],
                tails=[v[sum(t[2] for t in s["rows"]) :] for v in s["slots"].values()],
                preempt_events=sum(1 for l in (d / "natural-preempt.jsonl").open())
                if (d / "natural-preempt.jsonl").exists()
                else 0,
                import_receipt=s.get("import"),
            )
        )
    isol[r["id"]] = ss
    if not r["probed"] and r["source"].startswith("8388958"):
        groups[r["role"]].append([r["id"], hs])
rep = {
    k: dict(
        ids=[r[0] for r in v],
        all_output_hashes_present=all(
            all(all(h for h in rank) for rank in row[1]) for row in v
        ),
        same=[r[1] == v[0][1] for r in v],
        hashes=v[0][1],
    )
    for k, v in groups.items()
}
(dest / "isolation.json").write_text(json.dumps(isol, indent=2))
(dest / "repeatability.json").write_text(json.dumps(rep, indent=2))
print([(r["id"], r["role"], r["blocks"], r["exit"]) for r in runs])
