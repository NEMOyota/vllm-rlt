import json
from plan import SPARSE, write


def read(p):
    return json.loads(p.read_text())


def paths(root, label, widths, target=True):
    a, b = [read(root / f"{label}-r{rank}.json") for rank in (0, 1)]
    fields = [
        "op",
        "depth",
        "live",
        "physical",
        "prefill",
        "path",
        "req",
        "pos",
        "required",
    ]
    signature = lambda rows: [[r[k] for k in fields] for r in rows]
    if not a or signature(a) != signature(b):
        raise ValueError("missing or inconsistent TP rank plans: " + label)
    for n in widths:
        size = next(x for x in SPARSE if x >= n)
        steps = {
            (r["op"], r["depth"])
            for r in a
            if not r["prefill"]
            and r["live"] == n
            and r["physical"] == size
            and r["path"] == "graph"
            and (n == size or r["required"])
            and (
                label != "coverage"
                or all("width" + str(n) + "s" in req for req in r["req"])
            )
        }
        if {op for op, d in steps} != {"prelude", "core", "coda"} or {
            d for op, d in steps if op == "core"
        } != {0, 1, 2}:
            raise ValueError(f"UNCOVERED {n}->{size} in {label}: {steps}")
    return a


def guards(root, rank):
    entries = read(root / f"padPadded-slots-r{rank}.json")
    rows = [x for x in entries if len(x) == 7 and x[2] > x[1]]
    checks = [item for kind, *args in entries if kind == "canaries" for item in args[0]]
    if not rows or not checks:
        raise ValueError("UNCOVERED dummy lanes or page guards")
    if any(len(x) != 7 and x[0] != "canaries" for x in entries):
        raise ValueError("observer failure")
    if any(
        live != n or live != logits or set(pos) != {0} or tail != [-1]
        for _, live, physical, n, logits, pos, tail in rows
    ):
        raise ValueError("dummy position/slot/sampling leakage")
    if any(before != after or count != 0 for _, _, before, after, count in checks):
        raise ValueError("non-target page changed")
    return dict(rows=len(rows), page_checks=len(checks))


def compare_files(left, right, subset=None):
    import numpy as np

    with (
        np.load(left, allow_pickle=False) as a,
        np.load(right, allow_pickle=False) as b,
    ):
        pick = lambda z: {key for key in z.files if subset is None or subset(key)}
        ak, bk = pick(a), pick(b)
        if not ak:
            raise ValueError("no comparable tensors")
        diff = []
        for k in sorted(ak & bk):
            x, y = a[k], b[k]
            if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
                diff.append(k)
        return dict(count=len(ak), different=diff, missing=sorted(ak ^ bk))


def complete_state(file, need_logits=True, vocab_size=None):
    import numpy as np

    with np.load(file, allow_pickle=False) as z:
        fields = set(z.files)
        for n in (3, 5, 7):
            for pos in range(32, 36):
                for member in range(n):
                    suffix = f"-row{member}" if member else ""
                    for op, layers, depths in [
                        ("prelude", range(6), [0]),
                        ("core", range(6, 18), [0, 1, 2]),
                        ("coda", range(18, 24), [2]),
                    ]:
                        for d in depths:
                            for l in layers:
                                for s in ("kv", "conv0", "conv1", "conv2", "conv3"):
                                    k = f"{n}-{pos}-{op}-{d}{suffix}:layer{l}.{s}"
                                    if k not in fields or not z[k].size:
                                        raise ValueError("UNCOVERED " + k)
                    k = f"{n}-{pos}-coda-2{suffix}:logits"
                    if need_logits and (
                        k not in fields
                        or z[k].ndim != 1
                        or (
                            len(z[k]) != vocab_size
                            if vocab_size is not None
                            else len(z[k]) < 200058
                        )
                    ):
                        raise ValueError("UNCOVERED full vocabulary " + k)


def cost(root):
    results = []
    for ctx in (16, 192):
        for n, b in ((3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128)):
            for size, path in [(0, "eager"), (n, "exact"), (b, "padded")]:
                tag = f"cost-{ctx}-{n}-{size}-{path}"
                rows = paths(root, tag, [])
                for rank in (0, 1):
                    records = read(root / f"capture-bytes-r{rank}.json")
                    obs = read(root / f"{tag}-r{rank}.json") if rank else rows
                    found = set()
                    for r in obs:
                        if (
                            r["prefill"]
                            or r["live"] != n
                            or r["physical"] != (size or n)
                            or r["path"] != ("graph" if size else "eager")
                        ):
                            continue
                        op, d = r["op"], r["depth"]
                        payload = [
                            v[-1]
                            for v in records
                            if v[:4] == ["FULL", size, op, d if op == "core" else 0]
                        ]
                        count = r.get("collective_count")
                        if (
                            count is None
                            or r.get("collective_ms") is None
                            or (size and count != len(payload))
                        ):
                            continue
                        found.add((op, d))
                        results.append(
                            dict(
                                context=ctx,
                                rank=rank,
                                **r,
                                payload_bytes=sum(payload)
                                if size
                                else r["eager_bytes"],
                            )
                        )
                    if len(found) != 5:
                        raise ValueError(
                            "UNCOVERED payload/timing " + tag + f" rank {rank}"
                        )
    # Pair the same ordered live rows at the same token positions and pass.
    from collections import defaultdict
    from statistics import median
    import re

    pairs = defaultdict(lambda: defaultdict(list))
    for r in results:
        kind = (
            "eager"
            if r["path"] == "eager"
            else "exact"
            if r["physical"] == r["live"]
            else "padded"
        )
        ids = tuple(int(re.search(r"s(\d+)(?:-|$)", q)[1]) for q in r["req"])
        key = (
            r["context"],
            r["live"],
            r["rank"],
            r["op"],
            r["depth"],
            ids,
            tuple(r["pos"]),
        )
        pairs[key][kind].append(r["ms"])
    paired = []
    for key, v in pairs.items():
        if set(v) != {"eager", "exact", "padded"}:
            continue
        med = {k: median(s) for k, s in v.items()}
        paired.append(
            dict(
                context=key[0],
                live=key[1],
                rank=key[2],
                op=key[3],
                depth=key[4],
                ids=key[5],
                positions=key[6],
                stage_ms=med,
                padding_delta_ms=med["padded"] - med["exact"],
            )
        )
    write(root / "matched-stage-costs.json", paired)
    if (
        len({(v["context"], v["live"], v["rank"], v["op"], v["depth"]) for v in paired})
        != 2 * 6 * 2 * 5
    ):
        raise ValueError("UNCOVERED matched positions and stage costs")
    write(root / "graph-cost-database.json", results)
    summaries = []
    for file in sorted(root.glob("kernels-cost-kineto-*.json")):
        events = read(file)["traceEvents"]
        gpu = [e for e in events if e.get("cat") == "kernel" and "dur" in e]
        if not gpu:
            raise ValueError("missing device kernel activity " + file.name)
        nccl = [e for e in gpu if "nccl" in e["name"].lower()]
        summaries.append(
            dict(
                file=file.name,
                gpu_kernels=len(gpu),
                nccl_kernel_count=len(nccl),
                nccl_kernel_sum_us=sum(e["dur"] for e in nccl),
                nccl_names=sorted({e["name"] for e in nccl}),
            )
        )
    if len(summaries) != 6 * 3 * 5 * 2:
        raise ValueError("incomplete rank/kernel traces")
    write(root / "kernel-times.json", summaries)


def rng_rows(root):
    import re

    snapshots = []
    for name in ("shrink", "physical"):
        seen = {}
        for rank in (0, 1):
            for row in read(root / f"rng-{name}-r{rank}.json"):
                n = row["live"]
                if (
                    not n
                    == len(row["ids"])
                    == row["logit_rows"]
                    == len(row["seeds"])
                    == len(row["positions"])
                    == len(set(row["slots"]))
                ):
                    raise ValueError("wrong sampler row geometry")
                for req, seed, pos in zip(row["ids"], row["seeds"], row["positions"]):
                    m = re.search(r"rng(?:shrink|physical)s([0-2])(?:-|$)", req)
                    if m:
                        seen.setdefault((rank, int(m[1])), []).append((seed, pos))
        if {j for rank, j in seen} != {0, 1, 2} or any(
            vals != [(451 + j, i) for i in range(31, 43)]
            for (rank, j), vals in seen.items()
        ):
            raise ValueError("missing or wrong per-token sampler seed/position history")
        snapshots.append(seen)
    if snapshots[0] != snapshots[1]:
        raise ValueError("matched RNG rank histories differ")
