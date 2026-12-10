"""Export measured per-window and per-operator data without filling unavailable fields."""

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def table(path, rows, default=()):
    keys = list(dict.fromkeys(k for row in rows for k in row)) or list(default)
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def pct(xs, q):
    return sorted(xs)[math.ceil(q * len(xs)) - 1] if xs else None


def main(root, dest):
    raw = root / "out"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in [*sorted(raw.glob("K?.json")), raw / "lt/K2.json"]:
        if not p.is_file():
            continue
        k = p.stem if p.parent == raw else "K2-Lt"
        for item in read(p):
            item = dict(item)
            if "vs_ref" in item:
                item.update(item.pop("vs_ref"))
                test = "rounded-fp64"
            else:
                test = "width"
            rows.append(dict(test=test, backend=k, **item))
    rows.extend(dict(test="live-vs-rounded-fp64", **i) for i in read(raw / "fp64-live.json"))
    for item in read(raw / "real-cross.json"):
        for test in ("old_new", "vs_eager"):
            rows.append(
                dict(
                    test=test,
                    backend="K4",
                    **{k: item[k] for k in ("rank", "arm", "rep", "mode")},
                    **item[test],
                )
            )
    for batch, seed, m, pos, k3, row, eager, updated, moved in read(raw / "shapes.json"):
        rows.append(
            dict(
                test="shape",
                backend="K4",
                batch=batch,
                seed=seed,
                m=m,
                pos=pos,
                k3_diff=k3,
                row_diff=row,
                eager_graph_diff=eager,
                updated_diff=updated,
                moved_diff=moved,
            )
        )
    table(dest / "operator-correctness.csv", rows)
    records = []
    for p in sorted(raw.glob("queued-*-*.json")):
        for item in read(p):
            item.pop("samples_us")
            if item["backend"] in ("K3", "K4"):
                tile = read(raw / f"dispatch-{item['backend']}.json")[item["m"] - 1]
                item.update(
                    tile["config"],
                    ctas=math.prod(tile["grid"]),
                    registers=tile["registers"],
                    shared_bytes=tile["shared"],
                )
            records.append(item)
    table(dest / "operator-performance.csv", records)
    serving = []
    for p in sorted((root / "serving").glob("*/windows.jsonl")):
        budget, arm = p.parent.name.split("-")
        for line in p.read_text().splitlines():
            win = json.loads(line)
            rep = win["rep"]
            rs = win["requests"]
            if not rs:
                continue
            starts = [x["t0"] for x in rs]
            ends = [x["arrives"][-1][0] for x in rs]
            tokens = sum(len(x["ids"]) for x in rs)
            ttft = [(x["arrives"][0][0] - x["t0"]) * 1000 for x in rs]
            tpot = [
                (x["arrives"][-1][0] - x["arrives"][0][0]) * 1000 / (len(x["ids"]) - 1)
                for x in rs
                if len(x["ids"]) > 1
            ]
            itl = [
                (b[0] - a[0]) * 1000
                for x in rs
                if all(n == 1 for _, n in x["arrives"])
                for a, b in zip(x["arrives"], x["arrives"][1:])
            ]
            e = read(p.parent / "effective.json")
            nvalid = sum(all(n == 1 for _, n in x["arrives"]) for x in rs)
            serving.append(
                dict(
                    budget=budget,
                    arm=arm,
                    case=win["case"],
                    c=win["c"],
                    rep=rep,
                    tokens=tokens,
                    requests=len(rs),
                    output_tps=tokens / (max(ends) - min(starts)),
                    ttft_mean_ms=st.mean(ttft),
                    ttft_p95_ms=pct(ttft, 0.95),
                    tpot_mean_ms=st.mean(tpot),
                    tpot_p95_ms=pct(tpot, 0.95),
                    itl_p50_ms=pct(itl, 0.5),
                    itl_p95_ms=pct(itl, 0.95),
                    itl_count=len(itl),
                    itl_requests=nvalid,
                    kv_blocks=[x["blocks"] for x in e],
                    graph_samples=[x["capture_samples"] for x in e],
                )
            )
    table(
        dest / "serving-performance.csv",
        serving,
        ["budget", "arm", "case", "c", "rep", "output_tps"],
    )
    (dest / "environment.json").write_text((raw / "environment.json").read_text())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
