"""Read-only session checks. Keep every formal window in the primary estimate."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from collect import save
from metrics292 import metrics


def read_csv(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def pct(a, b):
    return 100.0 * (b / a - 1.0) if a else None


def audit(src: Path, grid: str, dest: Path):
    dest.mkdir(exist_ok=True, parents=True)
    gap = grid.startswith("miss")
    if grid == "h100":
        blocks = [{arm: arm + order for arm in "ABCX"} for order in ("1", "2")]
        pairs = ("AB", "AC", "BC", "CX", "AX", "BX")
    elif grid == "miss-h100":
        blocks = [{arm: "gap-" + arm + order for arm in "CJ"} for order in ("1", "2")]
        pairs = ("CJ",)
    else:
        plan, names = ("missnew", "CJ") if gap else ("main", "ABCPMDKX")
        blocks = [{arm: f"{lane}-{plan}-{arm}" for arm in names} for lane in "LR"]
        pairs = ("CJ",) if gap else ("AB", "AC", "BC", "CX", "AX", "CP", "CM", "DK", "KX")
    lookup = {j for b in blocks for j in b.values()}
    windows = {
        (r["job"], r["work"], r["stage"]): r
        for r in read_csv(src / "windows.csv")
        if r["test"] == "formal" and r["job"] in lookup
    }
    ids = json.loads((src / "ids.json").read_text())
    works = sorted({k for _, k, _ in windows})
    assert works and len(windows) == len(works) * len(lookup) * 3
    sigs = defaultdict(set)
    scores = []
    retry = []
    alerts = []
    resources = []
    for (job, key, stage), w in windows.items():
        sigs[key].add(w["hash"])
        if int(w["jit"]):
            alerts.append(dict(w))
        seq = ids[job][key + "@" + stage]["ids"]
        assert all(x is not None and len(x) > 0 for x in seq)
        assert len(seq) == int(w["requests"]) == int(w["complete"])
        assert int(w["output_tokens"]) == sum(len(x) for x in seq)
    assert all(len(s) == 1 for s in sigs.values())
    for r in read_csv(src / "sessions.csv"):
        name = r["job"]
        if name not in lookup:
            continue
        resource = {k: r[k] for k in ("job", "arm", "ready_s", "graphs", "nblocks", "drain", "preempt", "nan")}
        for key in ("peak_allocated", "peak_reserved"):
            for rank in ("0", "1"):
                resource[f"{key}_{rank}_GiB"] = float(r[key + "_" + rank]) / 2**30
        resource["highest_kv_window"] = max(
            int(w["sampled_peak_kv"] or 0) for (j, _, _), w in windows.items() if j == name
        )
        resources.append(resource)
    for key in works:
        for pair in [*pairs, *(arm + arm for arm in blocks[0])]:
            # Within-arm comparisons use the same repetition index across the two service starts.
            # On the 3080, the two starts also use different physical device pairs.
            eq = pair[0] == pair[1]
            groups = [(blocks[0], blocks[1])] if eq else [(b, b) for b in blocks]
            n = different = 0
            changed_indices = set()
            first = None
            for idx, (left, right) in enumerate(groups, 1):
                a, b = left[pair[0]], right[pair[1]]
                rows = []
                for r in range(1, 4):
                    stamp = f"formal-{r}"
                    x, y = [ids[j][key + "@" + stamp]["ids"] for j in (a, b)]
                    for i, (u, v) in enumerate(zip(x, y, strict=True)):
                        n += 1
                        assert len(u) == len(v)
                        if u != v:
                            different += 1
                            changed_indices.add(i)
                            t = next(j for j, (s, z) in enumerate(zip(u, v)) if s != z)
                            if first is None or t < first:
                                first = t
                    rows.append((windows[a, key, stamp], windows[b, key, stamp]))
                clean = [(x, y) for x, y in rows if not (int(x["jit"]) or int(y["jit"]))]
                for metric in metrics:
                    if not all(l.get(metric) and r.get(metric) for l, r in rows):
                        continue
                    X, Y = zip(*[(float(l[metric]), float(r[metric])) for l, r in rows])
                    assert all(math.isfinite(m) for m in (*X, *Y))
                    xm, ym = statistics.median(X), statistics.median(Y)
                    item = dict(pair=pair, order=idx, left=a, right=b, work=key,
                                metric=metric, before=xm, after=ym, change_pct=pct(xm, ym),
                                lower_count=sum(v < u for u, v in zip(X, Y)),
                                higher_count=sum(v > u for u, v in zip(X, Y)),
                                nonoverlap=(max(X) < min(Y) or max(Y) < min(X)),
                                clean_pairs=len(clean))
                    if clean and len(clean) < len(rows):
                        c = statistics.median(float(l[metric]) for l, _ in clean)
                        d = statistics.median(float(r[metric]) for _, r in clean)
                        item.update(clean_before=c, clean_after=d, clean_change_pct=pct(c, d))
                    scores.append(item)
            retry.append(dict(pair=pair, comparison="restarts" if eq else "revisions",
                              work=key, comparisons=n, different=different, rate_pct=100 * different / n,
                              drifting_inputs=len(changed_indices), earliest_token_index_0=first,
                              request_indices=sorted(changed_indices)))
    save(dest / "repeat-pairs.csv", retry)
    save(dest / "consistency.csv", scores)
    save(dest / "resources.csv", resources)
    save(dest / "jit-windows.csv", sorted(alerts, key=lambda r: (r["job"], r["stage"], r["work"])))
    print(grid, len(windows), "windows.", len(alerts), "overlap JIT warnings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("grid", choices=["h100", "nemo", "miss-nemo", "miss-h100"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    audit(args.src, args.grid, args.dest)
