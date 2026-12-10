"""Build a portable bundle of original first-operator operands; full states stay on nemo-server."""

import sys, json, torch
from pathlib import Path

root = Path(sys.argv[1])
n = int(sys.argv[2])
p = root / f"export/tp{n}-sync-100"
p.mkdir(exist_ok=True, parents=True)
runs = json.load(open(p / "runs.json"))
selected = {}
for s in sorted(
    runs,
    key=lambda r: Path(r["path"]).parent.joinpath("client-status.json").stat().st_mtime,
):
    if not (s["probed"] and s["deep"] and s["exit"] == 0):
        continue
    role = ("upstream-" if s["source"].startswith("704") else "") + s["role"]
    d = Path(s["path"])
    selected[role] = d
dest = root / f"raw-tp{n}"
dest.mkdir(exist_ok=True)
ix = []
first = json.loads((p / "small-padded/first.json").read_text())[0]
st, layer = first["stage"], first["layer"]
for role, d in selected.items():
    for rank in range(n):
        file = d / f"s{st}-r{rank}.pt"
        if not file.exists():
            continue
        x = torch.load(file, map_location="cpu", weights_only=False)
        taps = {k: t for k, t in x["taps"].items() if k.startswith(f"{layer}/")}
        state = [
            json.loads(l)
            for l in (d / f"stages-{rank}.jsonl").read_text().splitlines()
            if json.loads(l)["stage"] == st
        ][0]
        wfile = d / f"controller-{rank}.pt"
        out = dest / f"{role}-s{st}-r{rank}.pt"
        torch.save(
            dict(
                attempt=d.parent.name,
                stage=state,
                taps=taps,
                weights=torch.load(wfile, map_location="cpu", weights_only=False)
                if n == 2 and wfile.exists()
                else None,
            ),
            out,
        )
        ix.append(
            dict(
                attempt=d.parent.name,
                arm=role,
                rank=rank,
                stage=st,
                rows=state["rows"],
                raw_file=str(out),
                tensors={k: [str(t.dtype), list(t.shape)] for k, t in taps.items()},
            )
        )
(p / "tensor-index.json").write_text(json.dumps(ix, indent=2))
