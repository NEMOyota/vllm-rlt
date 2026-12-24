"""Predeclared experiment. All formal rows share the same proxy, seeds and KV policy."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


PIN = "6b013f57739fd3d7d3d009921b5391b27825cc49"
CANDIDATE = "59f7df4b0b79c5cd16333c4e059cc67dbb60b81d"
BLOCKS = 16384
BUDGET = BLOCKS * 2097152
SEQS = 32
PIECES = [128, 256, 384, 512]
SPARSE = [1, 2, 4, 8, 12, 16, 24, 32]
DENSE = list(range(1, 33))
# (prefill policy, decode policy, native, dual replica, primary workload)
CONFIG = {
    "A": ("native", "dense", True, False, True),
    "S": ("native", "sparse", True, False, True),
    "B": ("off", "off", False, False, False),
    "C": ("off", "exact", False, False, False),
    "D": ("off", "pad", False, False, False),
    "E": ("exact", "exact", False, False, False),
    "I": ("exact", "pad", False, False, False),
    "F": ("pad", "pad", False, False, True),
    "G": ("exact", "dense", False, False, True),
    "H": ("local", "dense", False, True, True),
}
# Profiles and lifetime tests get separate services. No worker hooks or profiler in timed runs.
AUDITS = ("auditG", "auditB", "auditA", "auditF", "auditH", "lifecycle")
ARMS = ("G", "A", "F", "S", "H", "B", "C", "D", "E", "I")
OPTIONS = ARMS + AUDITS
SESSIONS = (
    "auditG",
    "G",
    "A",
    "F",
    "S",
    "H",
    "B",
    "C",
    "D",
    "E",
    "I",
    "auditB",
    "auditF",
    "auditA",
    "auditH",
    "lifecycle",
)


def base(arm):
    return "G" if arm == "lifecycle" else arm.removeprefix("audit")


def spec(arm):
    return CONFIG[base(arm)]


def cfg(arm, role):
    p, d, native, dual, primary = spec(arm)
    tier = p if role == "P" else d
    graph = tier != "off"
    return dict(
        native=native,
        dual=dual,
        eager=not graph,
        blocks=1024 if arm == "lifecycle" else BLOCKS,
        budget=(1024 * 2097152 if arm == "lifecycle" else BUDGET),
        profiling=arm.startswith("audit"),
        life=arm == "lifecycle",
        pad=tier == "pad",
        pw=PIECES if graph and (role == "P" or dual) else [],
        widths=(DENSE if d == "dense" else SPARSE) if graph and (role == "D" or dual) else [],
        mode="NONE"
        if not graph
        else "FULL_AND_PIECEWISE"
        if dual
        else "PIECEWISE"
        if role == "P"
        else "FULL_DECODE_ONLY",
    )


W = json.loads((ROOT / "plans/community-inputs.json").read_text())
CONTROL = (
    "short1",
    "short3",
    "short5",
    "short8",
    "prefill8",
    "decode8",
    "paced4",
    "paced16",
    "mixed",
)
EXTRA = ("short4", "prefill1", "prefill4", "decode1", "decode4")


def formals(arm):
    # Missing W rows only. The existing G checkpoint already contains rounds 1 and 2.
    if arm not in ("A", "G", "F", "S", "H"):
        return
    for rep in ([2] if arm == "G" else [1, 2]):
        cases = list(W)
        if rep == 1:
            cases.reverse()
        for k in cases:
            yield f"{k}-{rep}"


def warm(key):
    name = key.rsplit("-", 1)[0]
    return "warm-" + name if name in W else None


def get_plans():
    a = json.loads((ROOT / "plans/control.json").read_bytes())["plans"]
    frozen = json.loads((ROOT / "plans/community-ids.json").read_bytes())
    assert len(frozen) == len(W) == 14
    for name, w in W.items():
        ids = frozen[name]
        assert digest(ids) == w["sha256"] and w["count"] == len(ids)
        assert list(map(len, ids)) == w["input_lens"]
        reqs = [
            dict(index=i, arrival=0, prompt=r, count=w["out_cap"], allow_eos=not w["ignore_eos"])
            for i, r in enumerate(ids)
        ]
        z = dict(concurrency=w["concurrency"], rate=0, requests=reqs)
        for j in range(3):
            a[f"{name}-{j}"] = z
        a["warm-" + name] = dict(z, requests=[dict(reqs[0], index=i) for i in range(8)])
    for j in range(3):
        z = a[f"short8-{j}"]
        for width in (3, 5):
            a[f"short{width}-{j}"] = dict(z, concurrency=width, requests=z["requests"][:width])
        prompts = a[f"prefill8-{j}"]["requests"]
        mix = [
            (65, 64),
            (128, 67),
            (513, 128),
            (4096, 64),
            (192, 123),
            (511, 96),
            (1024, 256),
            (128, 128),
        ]
        a[f"mixed-{j}"] = dict(
            rate=0,
            concurrency=8,
            requests=[
                dict(index=i, prompt=prompts[i]["prompt"][:n], count=m, arrival=0)
                for i, (n, m) in enumerate(mix)
            ],
        )
    for n in (32, 65, 128, 512, 513, 4096):
        # Single-request diagnostics only, no generated text included in the experiment kit.
        row = a["prefill8-0"]["requests"][0]
        a[f"match{n}"] = dict(
            concurrency=1,
            rate=0,
            requests=[dict(row, index=0, prompt=row["prompt"][:n], count=8, arrival=0)],
        )
    a["one"] = dict(a["match128"], requests=[dict(a["match128"]["requests"][0], count=1)])
    for n in (3, 5, 8, 32):
        a[f"route{n}"] = dict(
            concurrency=n,
            rate=0,
            requests=[
                dict(index=i, prompt=p, count=20, arrival=0)
                for i, p in enumerate(frozen["W2-c32-n64"][:n])
            ],
        )
    a["route"] = a["route8"]
    return a


def protocol():
    inputs = get_plans()
    return dict(
        pin=PIN,
        head=CANDIDATE,
        blocks=BLOCKS,
        budget=BUDGET,
        seqs=SEQS,
        control=CONTROL,
        extra=EXTRA,
        sessions=list(SESSIONS),
        roles={a: {r: cfg(a, r) for r in ("P", "D")} for a in OPTIONS},
        conditions=CONFIG,
        formal={a: list(formals(a)) for a in ARMS},
        plans={
            k: dict(
                n=len(v["requests"]),
                t=sum(r["count"] for r in v["requests"]),
                rate=v["rate"],
                c=v["concurrency"],
                hash=digest(v),
            )
            for k, v in inputs.items()
        },
    )


if __name__ == "__main__":
    data = protocol()
    (ROOT / "matrix.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(digest(data))
    for arm, rows in data["formal"].items():
        print(
            arm,
            len(rows),
            sum(data["plans"][k]["n"] for k in rows),
            sum(data["plans"][k]["t"] for k in rows),
        )
