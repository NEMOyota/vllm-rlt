"""Compare TP2 causal captures and the independent unforced output wave."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch


def read(p):
    return json.loads(p.read_text())


def discover(root):
    result = {}
    for p in root.glob("runs/*/*/argv.json"):
        args = read(p)
        flag = next(x[-1] for x in args if x.startswith("RLT_EXPERIMENT_BMM69655="))
        arm = "C" if "-C-" in p.parent.parent.name else "B"
        if (p.parent / "client-status.json").exists() and read(p.parent / "client-status.json").get(
            "client_exit"
        ) == 0:
            result[arm + flag] = p.parent / "data"
    return result


def rows(stage):
    return [(int(re.search(r"qualC8s(\d+)", x[0])[1]), *x[1:]) for x in stage["rows"]]


def fixed_pair(left, right):
    results = []
    for rank in (0, 1):

        def stages(d):
            return {
                s["stage"]: s
                for s in map(json.loads, (d / f"stages-{rank}.jsonl").read_text().splitlines())
            }

        a, b = stages(left), stages(right)
        for step in (36, 37, 38):
            assert sorted(rows(a[step])) == sorted(rows(b[step]))

            def tensors(d):
                return torch.load(d / f"s{step}-r{rank}.pt", weights_only=True, map_location="cpu")[
                    "taps"
                ]

            x, y = tensors(left), tensors(right)
            ids = rows(a[step])
            j = [rows(b[step]).index(k) for k in ids]
            edges = {}
            for k in sorted(x.keys() & y.keys()):
                if x[k].shape[0] != a[step]["width"] or y[k].shape[0] != b[step]["width"]:
                    continue
                u, v = x[k][: len(ids)], y[k][j]
                if u.shape != v.shape:
                    continue
                if "/expert." in k:
                    tag = k.partition("/")[0] + "/router.ids"
                    active = (x[tag][: len(ids)] >= 0) & (y[tag][j] >= 0)
                    u = u.reshape(*active.shape, -1)[active]
                    v = v.reshape(*active.shape, -1)[active]
                    if not u.numel():
                        continue
                edges[k] = dict(
                    neq=int(
                        (u.contiguous().view(torch.uint8) != v.contiguous().view(torch.uint8))
                        .reshape(u.numel(), -1)
                        .any(1)
                        .sum()
                    ),
                    n=u.numel(),
                    max_abs=float((u.float() - v.float()).abs().max()),
                )
            results.append(
                dict(
                    rank=rank,
                    stage=step,
                    targets=ids,
                    widths=[a[step]["width"], b[step]["width"]],
                    stack_equal=a[step]["stack_hash"] == b[step]["stack_hash"],
                    edges=edges,
                )
            )
    return results


def long_pair(left, right):
    def free(d):
        return json.loads((d / "concurrent.jsonl").read_text())

    t, u = free(left), free(right)
    assert len(t) == len(u) == 8 and all(len(a) == len(b) == 88 for a, b in zip(t, u))
    diffs = [
        [i, j, a, b]
        for i, (x, y) in enumerate(zip(t, u))
        for j, (a, b) in enumerate(zip(x, y))
        if a != b
    ]
    logits = []
    sys.path.insert(0, str(left.parents[3] / "tools"))
    from matched_recovery import geometry

    for rank in (0, 1):
        maps = [geometry(d, rank, "Recovery") for d in (left, right)]
        with (
            np.load(left / f"padRecovery-states-r{rank}.npz") as a,
            np.load(right / f"padRecovery-states-r{rank}.npz") as b,
        ):
            for key in sorted((set(a.files) | set(b.files))):
                if not key.endswith(":logits"):
                    continue
                stem = key.partition(":")[0]
                if key not in a or key not in b or any(m[1][stem] != 1 for m in maps):
                    logits.append(dict(rank=rank, key=key, missing_or_ambiguous=True))
                    continue
                x, y = a[key], b[key]
                logits.append(
                    dict(
                        rank=rank,
                        key=key,
                        shape=list(x.shape),
                        neq=int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32))),
                        max_abs=float(np.abs(x - y).max()),
                        argmax_equal=int(x.argmax()) == int(y.argmax()),
                        geometry_equal=maps[0][0][stem] == maps[1][0][stem],
                    )
                )
    return dict(
        total=sum(map(len, t)),
        different=diffs,
        request5_index55=[t[5][55], u[5][55]],
        logits=logits,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for mode, folder, func in [("stage", root, fixed_pair), ("free", root / "long", long_pair)]:
        cases = discover(folder)
        for flag in ("0", "1"):
            if "B" + flag in cases and "C" + flag in cases:
                (root / f"{mode}-{flag}.json").write_text(
                    json.dumps(func(cases["B" + flag], cases["C" + flag]))
                )
