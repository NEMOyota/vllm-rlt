"""Price the scheduled windows against matching TP2 rows from archive ae8a204."""

import csv
from functools import lru_cache
from statistics import median
from plan import KIT
from validate import read


@lru_cache
def historical():
    with (KIT / "history/performance-rounds.csv").open() as f:
        rows = {}
        for row in csv.DictReader(f):
            if row["tp"] != "2" or row["suite"] not in (
                "budget",
                "fixed-all",
                "same-kv",
            ):
                continue
            budget = (
                "fixed"
                if row["suite"] == "fixed-all"
                else "same-kv"
                if row["suite"] == "same-kv"
                else "memory"
            )
            wave = row["case"] + row["concurrency"]
            key = budget, row["mode"], wave, int(row["round"])
            if key in rows:
                raise ValueError(f"duplicate historical window {key}")
            rows[key] = float(row["duration_s"]), int(row["output_tokens"])
    with (KIT / "history/startup-windows.csv").open() as f:
        cold = {
            r["arm"]: int(r["ready_unix_s"]) - int(r["start_unix_s"])
            for r in csv.DictReader(f)
        }
    return rows, cold


def history_keys(job):
    family = {"A": "sparse", "B": "dense", "C": "sparse", "D": "native"}[job["arm"]]
    if job["budget"] == "same-kv":
        return "same-kv", "dense", "t2dense"
    budget = "memory" if job["budget"] == "memory" else "fixed"
    return budget, family, "t2" + ("fixed" if budget == "fixed" else "") + family


def windows(job):
    for index in [-1, *job["rounds"]]:
        for mode in job["modes"] if index % 2 else reversed(job["modes"]):
            for wave in job["waves"]:
                yield mode, wave, index


def forecast(jobs, completed=(), rate=8.79, partial=None):
    rows, cold = historical()
    observed = {}
    startup_ratios, window_ratios = {}, {}
    startup_seen = {}
    first_round = {}
    for job, path in [*completed, *([partial] if partial else [])]:
        if job["gate"] != "performance":
            continue
        key = jobs.index(job)
        hist_budget, family, start_key = history_keys(job)
        base = cold[start_key]
        if (path / "ready.json").exists():
            seconds = read(path / "ready.json")["wall_s"]
            startup_seen[key] = seconds
            startup_ratios.setdefault(family, []).append(seconds / base)
        samples = path / "timed-windows.json"
        timing = read(samples) if samples.is_file() else {}
        for mode, wave, r in windows(job):
            v = timing.get(f"{mode}-r{r}-{wave}")
            if v is None:
                continue
            observed[key, mode, wave, r] = v["wall_s"]
            if r >= 0:
                factor = v["wall_s"] / rows[hist_budget, mode, wave, r][0]
                window_ratios.setdefault((mode, wave), []).append(factor)
                if r == 0:
                    first_round[f"{job['budget']}/{mode}/{wave}/{job['role']}"] = v[
                        "tok_s"
                    ]
    starts = measured = warm = diagnostic = checks = tokens = warm_tokens = 0
    components = dict(
        startup=0.0, formal=0.0, warmup=0.0, diagnostic=0.0, production_check=0.0
    )
    remaining = dict.fromkeys(components, 0.0)
    completed_jobs = [j for j, _ in completed]
    for key, job in enumerate(jobs):
        if job["gate"] != "performance":
            continue
        starts += 1
        budget, family, start_key = history_keys(job)
        start = cold[start_key]
        components["startup"] += start
        if key not in startup_seen:
            remaining["startup"] += start * median(startup_ratios.get(family, [1.0]))
        for mode, wave, r in windows(job):
            seconds, n = rows[budget, mode, wave, r]
            category = "warmup" if r < 0 else "formal"
            if r < 0:
                warm += 1
                warm_tokens += n
            elif job["role"] == "production-check":
                category = "production_check"
                checks += 1
            else:
                measured += 1
                tokens += n
            components[category] += seconds
            if (key, mode, wave, r) not in observed:
                remaining[category] += seconds * median(
                    window_ratios.get((mode, wave), [1.0])
                )
        for mode in job["modes"]:
            diagnostic += 1
            w = job["diagnostic"]
            sec = rows[budget, mode, w, 0][0]
            components["diagnostic"] += sec
            if job not in completed_jobs:
                remaining["diagnostic"] += sec * median(
                    window_ratios.get((mode, w), [1.0])
                )

    def price(values):
        secs = sum(values.values())
        return dict(
            seconds=round(secs, 2),
            node_hours=round(secs / 3600, 3),
            usd=round(secs / 3600 * rate, 2),
            components_s={k: round(v, 2) for k, v in values.items()},
        )

    # Extra gates have no matched H100 timings before the first run. Report a
    # startup + prescribed-soak subtotal and explicitly enumerate missing work.
    other = {}
    measured_gate = {}
    for j, p in completed:
        timing = p.parent.parent / "attempt-timing.json"
        if j["gate"] != "performance" and timing.is_file():
            measured_gate.setdefault((j["gate"], j.get("kind")), []).append(
                read(timing)["seconds"]
            )
    pending = []
    for j in jobs:
        if j["gate"] == "performance" or j in completed_jobs:
            continue
        gate, kind = j["gate"], j.get("kind")
        name = gate + ("/" + kind if kind else "")
        observations = measured_gate.get((gate, kind))
        if observations:
            sec = median(observations)
        else:
            family = {
                "C": "sparse",
                "A": "sparse",
                "U": "sparse",
                "D": "native",
                "B": "dense",
            }[j["arm"]]
            sec = (
                0
                if gate == "preflight"
                else (2 if gate == "fail-stop" else 1)
                * cold["t2" + family]
                * median(startup_ratios.get(family, [1.0]))
            )
            if kind == "pressure":
                sec += 600
            pending.append(name)
        other[name] = other.get(name, 0) + sec
    subtotal = price({**remaining, **other})
    return dict(
        service_starts=sum(j["gate"] != "preflight" for j in jobs)
        + sum(j["gate"] == "fail-stop" for j in jobs),
        performance_starts=starts,
        formal_or_smoke_windows=measured,
        production_check_windows=checks,
        measured_output_tokens=tokens,
        warmup_windows=warm,
        warmup_output_tokens=warm_tokens,
        untimed_path_windows=diagnostic,
        historical_performance_proxy=price(components),
        remaining=price(remaining),
        remaining_suite_subtotal=subtotal,
        unpriced_gate_execution=sorted(set(pending)),
        observed_startup_s=startup_seen,
        first_round_tok_s=first_round,
        scope="Performance only. Diagnostics use uninstrumented history as a proxy; unmeasured families use 3080. Excludes setup, other gates, and downtime.",
    )
