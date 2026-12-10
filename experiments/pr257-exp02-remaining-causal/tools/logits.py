import json, zipfile, io, re, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
routes = json.load(open(root / "paths.json"))
for c in ("tp2-sync-100", "tp4-sync-100"):
    records = []
    for rank in range(int(c[2])):
        maps = []
        zs = []
        for path in map(Path, routes[c]):
            z = zipfile.ZipFile(path / f"padRecovery-states-r{rank}.npz")
            zs.append(z)
            available = set(z.namelist())
            m = {}
            stages = [
                r
                for r in json.load(open(path / f"padRecovery-rank{rank}.json"))["rows"]
                if r[2] == "stage" and r[3][1]
            ]
            for i, r in enumerate(stages):
                if r[3][0] != "coda":
                    continue
                for rid, pos, _, dep, pref in r[3][1]:
                    if pref:
                        continue
                    j = int(rid.split("qualC8s")[-1].split("-")[0])
                    k = (
                        f"8-{pos}-coda-{dep}"
                        + (f"-row{j}" if j else "")
                        + ":logits.npy"
                    )
                    if k in available:
                        m.setdefault(k, []).append([i, j, rid, pos])
            maps.append(m)
        for k in sorted(maps[0].keys() & maps[1].keys()):
            info = [m[k] for m in maps]
            if any(len(a) != 1 for a in info):
                continue
            xs = [
                np.load(io.BytesIO(z.read(k)), allow_pickle=False).reshape(-1)
                for z in zs
            ]
            stats = []
            for x in xs:
                ids = np.argsort(-x, kind="stable")[:5]
                stats.append(
                    dict(
                        greedy=int(ids[0]),
                        top5=ids.tolist(),
                        scores=x[ids].tolist(),
                        margin=float(x[ids[0]] - x[ids[1]]),
                    )
                )
            records.append(
                dict(
                    key=k,
                    rank=rank,
                    mapping=[v[0] for v in info],
                    arms=stats,
                    neq=int(np.sum(xs[0].view("u4") != xs[1].view("u4"))),
                    max_abs=float(np.abs(xs[0] - xs[1]).max()),
                )
            )
        for z in zs:
            z.close()
    (root / "export" / c / "historical-full-logits.json").write_text(
        json.dumps(records)
    )
    print(
        c,
        len(records),
        sum(v["arms"][0]["greedy"] != v["arms"][1]["greedy"] for v in records),
    )
