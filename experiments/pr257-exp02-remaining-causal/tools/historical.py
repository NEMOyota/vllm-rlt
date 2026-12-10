import csv, json, sys, re, zipfile, io
from pathlib import Path
import numpy as np

p = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
rows = json.loads((p / "tensor-index.json").read_text())["records"]
summary = json.loads((p / "first-difference-summary.json").read_text())
for case, start in [("tp2-sync-100", 36), ("tp4-sync-100", 127)]:
    d = out / case
    d.mkdir(exist_ok=True)
    records = {}
    zs = {}
    stats = []
    logs = []
    for r in rows:
        c, arm, rank, st, row, rid, pos, k, dt, sh, path = r
        if c != case:
            continue
        suffix = k.split(":")[-1]
        idx = (rank, st, re.search(r"qualC8s(\d+)", rid)[1], pos, suffix)
        records.setdefault(idx, {})[arm] = (path, k, rid)
    for idx, parts in sorted(records.items()):
        if len(parts) != 2:
            continue
        xs = []
        for path, k, rid in (parts["B"], parts["C"]):
            if path not in zs:
                zs[path] = zipfile.ZipFile(p / path)
            xs.append(
                np.load(io.BytesIO(zs[path].read(k + ".npy")), allow_pickle=False)
            )
        x, y = xs
        if x.shape != y.shape:
            continue
        diff = np.any(
            x.view("u1").reshape(x.size, x.itemsize)
            != y.view("u1").reshape(x.size, x.itemsize),
            1,
        )
        a = x.flatten().astype("d")
        b = y.flatten().astype("d")
        err = np.abs(a - b)
        stats.append(
            dict(
                rank=idx[0],
                stage=idx[1],
                member=idx[2],
                pos=idx[3],
                tensor=idx[4],
                key_B=parts["B"][1],
                key_C=parts["C"][1],
                dtype=str(x.dtype),
                shape=str(x.shape),
                neq=int(diff.sum()),
                n=x.size,
                max_abs=err.max(initial=0),
                mean_abs=err.mean() if err.size else 0,
                first=int(np.flatnonzero(diff)[0]) if diff.any() else None,
            )
        )
        if idx[4] == "logits":
            logs.append(
                dict(
                    index=idx,
                    arms=[
                        dict(
                            top5=(ii := np.argsort(-v, kind="stable")[:5]).tolist(),
                            scores=v[ii].tolist(),
                            margin=float(v[ii[0]] - v[ii[1]]),
                        )
                        for v in (a, b)
                    ],
                )
            )
    with (d / "historical.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=stats[0])
        w.writeheader()
        w.writerows(stats)
    (d / "logits.json").write_text(json.dumps(logs))
    (d / "lifecycle.json").write_text(json.dumps(summary[case]["pair"], indent=2))
    bad = [r for r in stats if r["neq"]]
    first = min(r["stage"] for r in bad)
    print(
        case,
        len(stats),
        first,
        [
            (r["rank"], r["member"], r["pos"], r["tensor"], r["neq"], r["max_abs"])
            for r in bad
            if r["stage"] == first and r["rank"] == 0
        ][:22],
    )
