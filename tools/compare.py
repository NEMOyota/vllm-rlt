"""Generate auditable, per-service comparisons. Standard library only."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "comparison"
SETS = {"joint": DATA / "tp2", "pair": DATA / "retest"}
PRIMARY = "W1 CB8 V8 W3 Decode Mixed-C8 Dynamic-C64 Dynamic-C128".split()
QUEUE = "overlap longfront pressure arrivals".split()
PROBES = ["L65", "L72"]
GATES = "output_tps ttft_p50_ms ttft_p95_ms tpot_p50_ms tpot_p95_ms".split()
RATES = ["output_tps", "completed_rps"]
COLUMNS = RATES + [
    f"{k}_p{q}_ms" for k in ("ttft", "tpot", "itl", "e2e") for q in (50, 95, 99)
]
for population in ("short", "long"):
    COLUMNS += [
        population + "_" + key
        for key in (
            "ttft_p50_ms ttft_p95_ms tpot_p95_ms itl_p95_ms e2e_p50_ms e2e_p95_ms "
            "firstgap50 firstgap95 early50 early95 t850 t895"
        ).split()
    ]


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, items):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def capacity(p):
    return 1536 if p.startswith("tight") else 3072


def native_phase(run, p):
    # Never switch the historical anchor between orders of the new study.
    return p if run == "joint" else ("tight" if p.startswith("tight") else "main")


def cell_values(batch, key):
    values = [float(row[key]) if row[key] else None for row in batch]
    return None if None in values else median(values)


def score(v, ref, key):
    return 100 * (v / ref if key in RATES else ref / v)


def gain(v, ref, key):
    return 100 * (v / ref - 1) * (1 if key in RATES else -1)


def build():
    inputs = defaultdict(list)
    for r in rows(SETS["joint"] / "requests.csv"):
        inputs[r["workload"], r["rep"]].append(r)
    groups = defaultdict(list)
    plans = {}
    for run, folder in SETS.items():
        plan = json.loads((folder / "plan.json").read_text())
        assert (
            plan["input_sha"]
            == "22374495ec6dead561a112acdb7dc2e886bfe10ba926d0596f05aae8732d895d"
        )
        expected = set()
        for service in plan["services"]:
            c = service["config"]
            p, a = c["phase"], c["arm"]
            assert c["capacity"] == capacity(p)
            plans[run, p, a] = service
            for w in c["names"]:
                expected.update((p, a, w, str(n)) for n in range(3))
        data = rows(folder / "windows.csv")
        assert len(expected) == len(data) == plan["formal"]
        for row in data:
            p, a, w, n = [row[k] for k in ("phase", "arm", "workload", "rep")]
            expected.remove((p, a, w, n))
            assert plans[run, p, a]["config"]["revision"] == row["revision"]
            jobs = inputs[w, n]
            assert {j["input_sha"] for j in jobs} == {row["input_sha"]}
            assert (
                int(row["requests"])
                == len(jobs)
                == int(row["merged_requests"]) + int(row["itl_requests"])
            )
            assert int(row["failed"]) == 0
            assert int(row["output_tokens"]) == sum(
                int(j["output_tokens"]) for j in jobs
            )
            assert math.isclose(
                float(row["output_tps"]),
                int(row["output_tokens"]) / float(row["wall_s"]),
            )
            groups[run, p, a, w].append(row)
        assert not expected
        print(
            run,
            len(data),
            "windows",
            *[
                sum(int(r[k]) for r in data)
                for k in ("requests", "output_tokens", "merged_requests")
            ],
            "requests, output tokens, merged",
        )
    assert len(plans) == 26 and len(groups) == 231
    for k, s in plans.items():
        if k[0] == "pair":
            original = plans["joint", native_phase(*k[:2]), k[2]]
            assert s["command"] == original["command"], k
    for group in groups.values():
        group.sort(key=lambda row: int(row["rep"]))
        assert [row["rep"] for row in group] == ["0", "1", "2"]
    return groups


def compare(groups):
    results, paired, coverage = [], [], []
    scores = defaultdict(list)
    for (run, p, a, w), batch in groups.items():
        np = native_phase(run, p)
        ref = groups["joint", np, "A", w]
        course = "serving" if w in PRIMARY else "probe" if w in PROBES else "arrivals"
        common = dict(
            run=run, phase=p, blocks=capacity(p), arm=a, workload=w, suite=course
        )
        coverage.append(
            dict(
                **common,
                **{
                    k: sum(int(x[k]) for x in batch)
                    for k in (
                        "requests",
                        "output_tokens",
                        "failed",
                        "itl_requests",
                        "merged_requests",
                        "itl_intervals",
                        "short_eligible",
                        "long_eligible",
                    )
                },
            )
        )
        for key in COLUMNS:
            val = cell_values(batch, key)
            if val is None:
                continue
            baseline = cell_values(ref, key)
            assert baseline and val > 0
            pct = score(val, baseline, key)
            parts = dict(
                **common,
                metric=key,
                unit="tok/s"
                if key == "output_tps"
                else "req/s"
                if key == "completed_rps"
                else "ms",
            )
            reading = "same study" if run == "joint" else "historical only"
            main = course == "serving" and key in GATES
            results.append(
                dict(
                    **parts,
                    **{f"window{i + 1}": r[key] for i, r in enumerate(batch)},
                    median=val,
                    native_source=reading,
                    native_phase=np,
                    native=baseline,
                    native_pct=round(pct, 5),
                    improvement_pct=round(gain(val, baseline, key), 5),
                    assessment=("at least 95%" if pct >= 95 else "below 95%")
                    if main and run == "joint"
                    else "context only",
                )
            )
            if main and a != "A":
                scores[run, p, a].append((pct, w, key))
            for control in {"G1": ["F"], "G2": ["F", "G1"], "G3": ["F", "G2"]}.get(
                a, []
            ):
                src = groups.get((run, p, control, w))
                if not src:
                    continue
                v0 = cell_values(src, key)
                assert v0 and all(
                    b["input_sha"] == f["input_sha"] for b, f in zip(batch, src)
                )
                paired.append(
                    dict(
                        **parts,
                        control=control,
                        control_median=v0,
                        arm_median=val,
                        improvement_pct=round(gain(val, v0, key), 5),
                        wins_of_3=sum(
                            gain(float(b[key]), float(f[key]), key) > 0
                            for b, f in zip(batch, src)
                        ),
                    )
                )
    stats = []
    for (run, p, a), metrics in scores.items():
        worst, w, name = min(metrics)
        stats.append(
            dict(
                run=run,
                phase=p,
                arm=a,
                at_least_95=sum(t[0] >= 95 for t in metrics),
                measured=len(metrics),
                lowest_score_pct=round(worst, 5),
                workload=w,
                metric=name,
                native_source="same study" if run == "joint" else "historical only",
            )
        )
        print(
            run,
            p,
            a,
            stats[-1]["at_least_95"],
            "/",
            len(metrics),
            round(worst, 2),
            w,
            name,
        )
    save("attainment", results)
    save("below-95", [r for r in results if float(r["native_pct"]) < 95])
    save("scope", stats)
    save("coverage", coverage)
    save("scheduling", paired)


def check_queue(groups):
    events = rows(OUT / "queue-timings.csv")
    d = defaultdict(list)
    for r in events:
        d[r["run"], r["phase"], r["arm"], r["workload"], int(r["rep"])].append(r)
    for key, batch in groups.items():
        if key[-1] not in QUEUE + ["Mixed-C8"]:
            continue
        for rep, raw in enumerate(batch):
            req = d.pop((*key, rep))
            assert len(req) == int(raw["requests"])
            for cohort in ("short", "long"):
                subset = [
                    r for r in req if (int(r["prompt"]) <= 256) == (cohort == "short")
                ]
                for src, tgt in (
                    ("ttft_ms", "ttft_p95_ms"),
                    ("first_gap_ms", "firstgap95"),
                    ("time_to_8_ms", "t895"),
                    ("e2e_ms", "e2e_p95_ms"),
                ):
                    values = sorted(float(r[src]) for r in subset if r[src])
                    i = 0.95 * (len(values) - 1)
                    value = values[int(i)] + (i - int(i)) * (
                        values[math.ceil(i)] - values[int(i)]
                    )
                    assert abs(value - float(raw[cohort + "_" + tgt])) < 1.1e-5
    assert not d
    print(len(events), "queue and mixed timings checked")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    groups = build()
    check_queue(groups)
    compare(groups)
