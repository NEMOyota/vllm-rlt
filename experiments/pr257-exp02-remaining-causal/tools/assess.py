import csv, json, sys, re
from pathlib import Path
import torch

torch.set_num_threads(1)
root = Path(sys.argv[1])
n = int(sys.argv[2])
a = Path(sys.argv[3])
b = Path(sys.argv[4])
out = root / sys.argv[5]
out.mkdir(parents=True, exist_ok=True)


def ident(x):
    return [x[0].split("qualC8s")[-1].split("-")[0], *x[1:]]


def trace(p, r):
    return [json.loads(l) for l in (p / f"stages-{r}.jsonl").read_text().splitlines()]


def vals(p, r):
    v = torch.load(p / f"entry-{r}.pt", map_location="cpu", weights_only=False)
    g = {
        name: x
        for x in json.load(open(p / "ranks.json"))[r]["groups"]
        for name in x["names"]
    }
    rows = v["stage"]["rows"]
    vmap = {}
    for j, row in enumerate(rows):
        key = tuple(ident(row)[:2])
        fields = {
            "embedding": v["inputs"][0][0, j],
            "position": v["inputs"][3][j : j + 1],
        }
        for k, (st, dt, shape, stride, offset) in v["owners"].items():
            t = (
                v["caches"][st]
                .view(getattr(torch, dt.split(".")[-1]))
                .as_strided(shape, stride, offset)
            )
            bt = v["meta"][k]["block_table"]
            win = re.search(r"sliding_window=(\d+)", g[k]["params"])
            pos = row[1]
            ix = torch.arange(max(0, pos - int(win[1]) + 1) if win else 0, pos)
            pg = bt[j, ix // shape[2]].long()
            assert bool((pg > 0).all())
            fields[k] = t[pg, :, ix % shape[2]]
        import hashlib

        vmap[key] = {
            k: hashlib.sha256(
                t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            for k, t in fields.items()
        }
    return vmap


def metrics(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    aa = x.contiguous().reshape(-1)
    bb = y.contiguous().reshape(-1)
    bad = (
        aa.view(torch.uint8).reshape(len(aa), -1)
        != bb.view(torch.uint8).reshape(len(bb), -1)
    ).any(1)
    u = aa.double()
    v = bb.double()
    delta = (u - v).abs()
    return dict(
        shape=list(x.shape),
        dtype=str(x.dtype),
        neq=int(bad.sum()),
        n=len(aa),
        rate=float(bad.double().mean()),
        max_abs=float(delta.max()),
        mean_abs=float(delta.mean()),
        rel_l2=float(delta.norm() / u.norm()) if u.norm() else None,
        first=int(bad.nonzero()[0]) if bad.any() else None,
        nan=int(u.isnan().sum() + v.isnan().sum()),
        inf=int(u.isinf().sum() + v.isinf().sum()),
    )


keys = "embedding norm.q norm.k norm.v proj.q proj.r proj.k proj.v proj.gate proj.sinks decode.q decode.rel.keys0_64 decode.gate decode.sinks attention.out o_proj.out conv2.reduced conv2.out mlp.in router.ids router.weights expert.w13 expert.w2 pre_moe_sum mlp.out conv3.reduced conv3.out layer0.residual layer0.next".split()
keys[keys.index("mlp.in") : keys.index("mlp.in")] = [
    "conv2.mix0",
    "mlpblend.dest0",
    "mlpblend.msg0",
    "mlpblend.pair0",
    "mlpblend.down0",
    "mlpblend.up0",
    "mlpblend.gain0",
    "mlpblend.out0",
]
keys[keys.index("norm.q") : keys.index("norm.q")] = [
    f"attnblend.{name}{j}"
    for name in ("dest", "msg", "pair", "down", "up", "gain", "out")
    for j in range(3)
]
both_large = all(
    "EXACT_LARGE=1" in json.load(open(p.parent / "argv.json")) for p in (a, b)
)
targets = 6 if n == 2 else 3
results = []
prep = {}
stages = []
for rank in range(n):
    x, y = vals(a, rank), vals(b, rank)
    prep[rank] = {
        str(k): dict(
            left=v,
            right=y.get(k),
            different=[fn for fn, h in v.items() if (y.get(k) or {}).get(fn) != h],
        )
        for k, v in list(x.items())[:targets]
        if k in y
    }
    for s, t in zip(trace(a, rank), trace(b, rank)):
        ls = list(map(ident, s["rows"]))
        rs = list(map(ident, t["rows"]))
        L = min(len(ls), len(rs), targets if both_large else len(ls))
        assert ls[:L] == rs[:L] and s["op"] == t["op"] and s["stage"] == t["stage"], (
            s["stage"],
            ls,
            rs,
        )
        st = s["stage"]
        stages.append(
            dict(
                stage=st,
                rank=rank,
                rows=ls[:L],
                widths=[s["width"], t["width"]],
                fallback=[s["fallback"], t["fallback"]],
                whole_stack_equal=(s["stack_hash"] == t["stack_hash"])
                if len(ls) == len(rs)
                else None,
            )
        )
        path = f"s{st}-r{rank}.pt"
        if not (a / path).exists() or not (b / path).exists():
            continue
        A, B = [
            torch.load(p / path, map_location="cpu", weights_only=False)["taps"]
            for p in (a, b)
        ]
        for i in s["layers"]:
            for k in keys:
                tag = f"{i}/{k}"
                if tag not in A or tag not in B:
                    continue
                for j, (rid, pos, *_) in enumerate(ls[:L]):
                    xx = A[tag][j]
                    yy = B[tag][j]
                    if xx.shape != yy.shape or xx.dtype != yy.dtype:
                        print(
                            "unmatched tap shape",
                            st,
                            tag,
                            list(xx.shape),
                            list(yy.shape),
                            xx.dtype,
                            yy.dtype,
                        ) if j == 0 else None
                        continue
                    if k.startswith("expert."):
                        mask = (A[f"{i}/router.ids"][j] >= 0) & (
                            B[f"{i}/router.ids"][j] >= 0
                        )
                        xx = xx.reshape(len(mask), -1)[mask]
                        yy = yy.reshape(len(mask), -1)[mask]
                        if not xx.numel():
                            continue
                    results.append(
                        dict(
                            rank=rank,
                            stage=st,
                            layer=i,
                            op=k,
                            request=rid,
                            pos=pos,
                            **metrics(xx, yy),
                        )
                    )
(out / "prestate.json").write_text(json.dumps(prep))
(out / "stages.json").write_text(json.dumps(stages))
bad = sorted(
    (r for r in results if r["neq"]),
    key=lambda r: (r["stage"], r["layer"], keys.index(r["op"]), r["rank"]),
)
(out / "first.json").write_text(json.dumps(bad[:10], indent=2))
print(
    "first",
    bad[:1],
    "bad prestate",
    sum(len(v["different"]) for x in prep.values() for v in x.values()),
)
if results:
    with (out / "operators.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
