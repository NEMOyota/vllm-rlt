"""Validate the close-out records against logical identity, geometry and stage scope."""

from pathlib import Path
import json, sys

root = Path(sys.argv[1])
n = int(sys.argv[2])
case = root / f"export/tp{n}-sync-100"


def load(f):
    return json.load(open(case / f))


runs = load("runs.json")
rpt = load("repeatability.json")
iso = load("isolation.json")
done = {
    k: (len(v["ids"]) >= 3 and v["all_output_hashes_present"] and all(v["same"]))
    for k, v in rpt.items()
}
own = []
for r in runs:
    d = Path(r["path"])
    f = d / "eviction-refs.jsonl"
    if f.exists():
        for ev in map(json.loads, f.read_text().splitlines()):
            a, b = ev["before"], ev["after"]
            own.append(
                dict(
                    run=r["id"],
                    role=r["role"],
                    victim=ev["victim"],
                    pages=ev["pages"],
                    before=a["ref_cnt"],
                    after=b["ref_cnt"],
                    other_before=a["other_request_references"],
                    other_after=b["other_request_references"],
                    victim_after=b["victim_groups"],
                )
            )
small = [
    r
    for r in runs
    if r["role"] == "small"
    and r["probed"]
    and r["deep"]
    and r["exit"] == 0
    and r["source"].startswith("8388")
]
stage = 36 if n == 2 else 127
probes = []
for pair in (
    "small-padded",
    "small-large",
    "padded-large",
    "up-small-vs-small",
    "up-large-vs-large",
    "up-small-vs-up-large",
):
    p = case / pair
    if not (p / "first.json").exists():
        continue
    import csv

    s = list(csv.DictReader((p / "operators.csv").open()))
    m = json.load(open(p / "prestate.json"))
    states = json.load(open(p / "stages.json"))
    valid = all(
        len(v) == (6 if n == 2 else 3)
        and all(len(x["left"]) == 98 and not x["different"] for x in v.values())
        for v in m.values()
    )
    probes.append(
        dict(
            pair=pair,
            ranks=len(m),
            common_prestate=valid,
            stage=stage,
            observations=len(s),
            unequal=sum(int(r["neq"]) > 0 for r in s),
            first=json.load(open(p / "first.json"))[:1],
            any_eager=any(any(x["fallback"]) for x in states),
        )
    )
idx = dict(
    repeat_checks=done,
    isolations_checked=len(iso),
    forbidden_bytes=sum(sum(r["outside"]) for s in iso.values() for r in s),
    padding_slots_valid=all(
        all(
            all(all(t == -1 for t in tail) for tail in r["tails"]) for r in iso[x["id"]]
        )
        for x in runs
        if x["id"] in iso and x["role"] == "padded"
    ),
    references=own,
    pairs=probes,
)
(case / "acceptance.json").write_text(json.dumps(idx, indent=2))
print(
    done,
    [(q["pair"], q["common_prestate"], q["unequal"]) for q in probes],
    idx["forbidden_bytes"],
)
