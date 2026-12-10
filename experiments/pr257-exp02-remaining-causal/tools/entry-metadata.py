"""Index allocation, logical row positions and valid forward metadata on actual traced runs."""

import hashlib, json, re, sys
from pathlib import Path
import torch

r = Path(sys.argv[1])
n = int(sys.argv[2])
dest = r / f"export/tp{n}-sync-100"
runs = json.loads((dest / "runs.json").read_text())
cases = {}
for rec in sorted(
    runs, key=lambda v: (Path(v["path"]).parent / "client-status.json").stat().st_mtime
):
    if rec["exit"] or not rec["probed"] or not rec["deep"]:
        continue
    role = ("upstream-" if rec["source"].startswith("704") else "") + rec["role"]
    cases[role] = rec
summary = {}
for role, v in cases.items():
    d = Path(v["path"])
    summary[role] = {}
    for rank in range(n):
        obj = torch.load(
            d / f"entry-{rank}.pt", map_location="cpu", mmap=True, weights_only=False
        )
        result = {}
        groups = json.load((d / "ranks.json").open())[rank]["groups"]
        lookup = {name: i for i, g in enumerate(groups) for name in g["names"]}
        rows = obj["stage"]["rows"]
        pages = [set(), set()]
        for name, (storage, dt, shape, stride, offset) in obj["owners"].items():
            md = obj["meta"][name]
            table = md["block_table"]
            sl = md["slot_mapping"]
            group = lookup[name]
            win = re.search(r"sliding_window=(\d+)", groups[group]["params"])
            for j, row in enumerate(rows):
                pos = row[1]
                block = shape[2]
                ix = torch.arange(max(0, pos - int(win[1]) + 1) if win else 0, pos + 1)
                ids = table[j, ix // block].long()
                slot = int(sl[j])
                assert slot == int(ids[-1]) * block + pos % block
                assert offset % stride[0] == 0
                pages[j >= (6 if n == 2 else 3)].update(
                    (storage, offset // stride[0] + pg) for pg in ids.tolist()
                )
            if str(group) not in result:

                def fmt(x):
                    if not torch.is_tensor(x):
                        return x
                    if x.numel() <= 256:
                        return {"shape": list(x.shape), "values": x.tolist()}
                    return {
                        "shape": list(x.shape),
                        "dtype": str(x.dtype),
                        "sha256": hashlib.sha256(
                            x.reshape(-1)
                            .contiguous()
                            .view(torch.uint8)
                            .numpy()
                            .tobytes()
                        ).hexdigest(),
                    }

                result[str(group)] = {
                    "sample_owner": name,
                    "metadata": {k: fmt(t) for k, t in md.items()},
                    "owners": groups[group]["names"],
                }
        summary[role][rank] = dict(
            run=v["id"],
            rows=rows,
            mode=obj["stage"]["mode"],
            target_pages=len(pages[0]),
            control_pages=len(pages[1]),
            overlap=len(pages[0] & pages[1]),
            checked_owner_slots=len(obj["owners"]) * len(rows),
            groups=result,
        )
(dest / "entry-metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
