"""Characterize first admission opportunities in untimed scheduler evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from statistics import median, quantiles
from pathlib import Path

from aggregate import ROOT, emit, load


def timeline(events, name, config, rows):
    active = [x for x in events if x["event"] == "dispatch"]
    admits = {}
    arrival = {x["req"]: x["ts"] for x in events if x["event"] == "add"}
    for e in active:
        for rid in e["admitted"]:
            admits.setdefault(rid, e["ts"])
    assert set(admits) == set(arrival)
    result = []
    for rid, at in arrival.items():
        start = admits[rid]
        (client,) = [r for r in rows if r["request_id"] in rid]
        req = client["request_id"]
        entry = client["start"]
        first_output = client["events"][0][0]
        assert entry <= at <= start <= first_output <= client["end"]
        first_token_ns = first_output - entry
        before_commit = [e for e in active if rid in e["d_hits"]]
        preemptions = [e for e in events if e["event"] == "preempt" and e["req"] == rid]
        later = [e for e in active if rid in e["admitted"] and e["ts"] > start]
        early_core = 0
        mixed_early = 0
        prompt = next(
            e["prompt"] for e in events if e["event"] == "add" and e["req"] == rid
        )
        for dispatch in events:
            if dispatch["event"] != "schedule" or dispatch["op"] != "core":
                continue
            ss = dispatch["spans"]
            x = sum(
                1
                for s in ss
                if s[0] == rid and not s[4] and prompt <= s[1] < prompt + 7
            )
            early_core += x
            if any(s[4] for s in ss):
                mixed_early += x
        pre = [
            e
            for e in active
            if at <= e["ts"] < start and rid in e["waiting"] and e["rows"]
        ]
        counts = Counter(e["waiting"][rid][1] for e in pre)
        eligible = [e for e in pre if e["waiting"][rid][1] == "eligible_snapshot"]
        preludes = [e for e in eligible if e["op"] == "prelude"]
        older = {r for r in arrival if arrival[r] < at}
        bypass = {r for r in arrival if arrival[r] > at and admits[r] < start}

        def times_ms(t):
            return (t - at) / 1e6

        first_eligible = times_ms(eligible[0]["ts"]) if eligible else None
        result.append(
            dict(
                phase=config["phase"],
                arm=config["arm"],
                workload=name,
                request=req,
                admission_ms=times_ms(start),
                client_to_add_ms=(at - entry) / 1e6,
                admission_to_first_ms=(first_output - start) / 1e6,
                client_ttft_ms=first_token_ns / 1e6,
                queue_fraction_of_ttft=(start - at) / first_token_ns,
                client_e2e_ms=(client["end"] - entry) / 1e6,
                preemptions=len(preemptions),
                preemptions_before_first=sum(
                    e["ts"] < first_output for e in preemptions
                ),
                readmissions=len(later),
                lookahead_submissions=len(before_commit),
                early_core_spans=early_core,
                early_mixed_core_spans=mixed_early,
                earlier_arrivals=len(older),
                older_still_unadmitted_at_arrival=sum(admits[r] > at for r in older),
                later_arrivals_admitted_first=len(bypass),
                waits_before_first_admission=len(pre),
                resource_limited=counts["slots"] + counts["kv_at_entry"],
                throttled=counts["throttle"] + counts["prefill_window"],
                not_ready=counts["not_ready"],
                eligible=len(eligible),
                elapsed_first_eligible_skip_ms=first_eligible,
                eligible_prelude=len(preludes),
                eligible_other=len(eligible) - len(preludes),
                eligible_prelude_with_running=sum(
                    bool(e["rf_contested"]) for e in preludes
                ),
                eligible_prelude_no_admit=sum(not e["admitted"] for e in preludes),
                eligible_prelude_older_waiters=sum(
                    any(o in e["waiting"] for o in older) for e in preludes
                ),
            )
        )
    return result


def summarize(rows):
    indexed = defaultdict(list)
    for r in rows:
        indexed[r["phase"], r["arm"], r["workload"], r["cohort"]].append(r)
    assert len(indexed) == 96
    for (phase, arm, w, cohort), rs in indexed.items():
        p = dict(phase=phase, arm=arm, workload=w, cohort=cohort, requests=len(rs))
        for k in (
            "client_to_add_ms",
            "admission_ms",
            "admission_to_first_ms",
            "client_ttft_ms",
            "client_e2e_ms",
            "waits_before_first_admission",
            "queue_fraction_of_ttft",
        ):
            vals = [r[k] for r in rs]
            p[k + "_p50"] = median(vals)
            p[k + "_p95"] = (
                quantiles(vals, n=20, method="inclusive")[-1]
                if len(vals) > 1
                else vals[0]
            )
            p[k + "_max"] = max(vals)
        for k in (
            "resource_limited",
            "throttled",
            "not_ready",
            "eligible",
            "eligible_prelude",
            "eligible_prelude_no_admit",
            "eligible_prelude_older_waiters",
            "preemptions",
            "preemptions_before_first",
            "readmissions",
            "lookahead_submissions",
            "early_core_spans",
            "early_mixed_core_spans",
        ):
            p[k + "_total"] = sum(r[k] for r in rs)
        p["requests_passed_by_younger"] = sum(
            r["later_arrivals_admitted_first"] > 0 for r in rs
        )
        p["max_later_admissions_ahead"] = max(
            r["later_arrivals_admitted_first"] for r in rs
        )
        yield p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("destination", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    fields = ("phase", "arm", "workload", "request")

    def key(row):
        return tuple(row[x] for x in fields)

    by_id = {key(r): r for r in load(args.destination / "wait-requests.csv")}
    rows = []
    for d in sorted(args.runs.glob("audit-*")):
        if not d.is_dir():
            continue
        with (d / "scheduler.jsonl").open() as f:
            all_events = [json.loads(s) for s in f]
        config = json.loads((d / "config.json").read_text())
        for i, name in enumerate(config["names"]):
            w = json.loads((d / f"audit{i}.json").read_text())
            events = [e for e in all_events if w["begin"] <= e["ts"] <= w["end"]]
            group = timeline(events, name, config, w["raw"])
            for row in group:
                r = by_id[key(row)]
                assert row["waits_before_first_admission"] == int(r["wait_dispatches"])
                assert row["admission_ms"] == float(r["wait_ms"])
                assert row["eligible"] == int(r["eligible"])
                assert row["resource_limited"] + row["throttled"] + row[
                    "not_ready"
                ] + row["eligible"] == int(r["wait_dispatches"])
                row["cohort"] = r["cohort"]
                row["budget"] = int(r["budget"])
                row["prompt"] = int(r["prompt"])
            rows.extend(group)
    assert set(by_id) == {key(r) for r in rows} and len(by_id) == len(rows)
    emit(args.destination / "opportunities.csv", rows)
    emit(args.destination / "cohort-waits.csv", list(summarize(rows)))
    print("checked scheduler opportunities for", len(rows), "requests")
