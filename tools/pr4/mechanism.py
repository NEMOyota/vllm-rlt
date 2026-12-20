"""Keep scheduler-entry, actual execution and receipt data separate."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from aggregate import ROOT, W, emit, load, med


def read(path):
    return json.loads(path.read_bytes())


def groups(rows):
    def kind(prefills, n):
        return "prefill" if prefills == n else "mixed" if prefills else "decode"

    for ev in rows:
        if isinstance(ev, dict):
            spans = ev["spans"]
            prompts = sum(bool(x[4]) for x in spans)
            yield ev["op"], kind(prompts, len(spans)), len(spans), sum(x[2] for x in spans), None, 0
        else:
            op, size, tokens, physical, decode, direct = ev
            assert 0 <= decode <= size and size > 0 and physical >= tokens >= size, (
                op,
                size,
                tokens,
                physical,
                decode,
                direct,
            )
            yield op, kind(size - decode, size), size, tokens, physical, direct


def collapse(rows):
    out = {}
    for pass_type, k, n, tokens, phys, direct in groups(rows):
        k1 = (pass_type, k)
        cnt = out.setdefault(k1, Counter())
        cnt.update(n=1, useful_rows=n, live_tokens=tokens, capacity=phys or 0, direct=direct)
    return out


def actual(folder):
    stats = []
    checks = []
    for d in sorted(folder.glob("audit-*")):
        if not d.is_dir():
            continue
        conf = read(d / "config.json")
        tape = [json.loads(x) for x in (d / "scheduler.jsonl").read_text().splitlines()]
        for i, key in enumerate(conf["names"]):
            code = f"audit{i}"
            obs = read(d / (code + ".json"))
            hits = [x for x in tape if obs["begin"] <= x["ts"] <= obs["end"]]
            steps = [x for x in hits if x["event"] == "schedule"]
            calls = [x for x in hits if x["event"] == "dispatch"]
            assert sum(bool(x["rows"]) for x in calls) == len(steps)
            for ev, s in zip((c for c in calls if c["rows"]), steps, strict=True):
                assert ev["op"] == s["op"] and ev["rows"] == len(s["spans"])
                assert ev["tokens"] == sum(x[2] for x in s["spans"])
            physical = read(d / ("physical-" + code + "-r0.json"))
            assert physical == read(d / ("physical-" + code + "-r1.json"))
            detail = dict(phase=conf["phase"], arm=conf["arm"], workload=key, blocks=conf["capacity"])
            logical = collapse(steps)
            actual = collapse(physical)
            for kind, source in [("dispatch", logical), ("per_rank_forward", actual)]:
                for (op, mix), cnt in sorted(source.items()):
                    n = cnt["n"]
                    stats.append(
                        dict(
                            **detail,
                            source=kind,
                            op=op,
                            mix=mix,
                            count=n,
                            useful_rows=cnt["useful_rows"],
                            live_tokens=cnt["live_tokens"],
                            mean_spans=cnt["useful_rows"] / n,
                            mean_useful_tokens=cnt["live_tokens"] / n,
                            physical_tokens=cnt["capacity"] or None,
                            padded_tokens=(cnt["capacity"] - cnt["live_tokens"])
                            if cnt["capacity"]
                            else None,
                            direct_core=cnt["direct"] if kind != "dispatch" else None,
                        )
                    )
            adds = [x for x in hits if x["event"] == "add"]
            released = [x for x in hits if x["event"] == "release"]
            preempts = [x for x in hits if x["event"] == "preempt"]
            assert len(adds) == len(released)
            assert all(
                x["increment"] == 1 and x["preserved"] and not any(x["remaining"]) for x in preempts
            )
            assert len({x["req"] for x in released}) == len(released)
            assert all(
                not any(x["remaining"]) and not x["placeholders"] and not x["inflight"]
                for x in released
            )
            logical_tokens = Counter()
            real_tokens = Counter()
            for (op, mix), cnt in logical.items():
                logical_tokens[op] += cnt["live_tokens"]
            for (op, mix), cnt in actual.items():
                real_tokens[op] += cnt["live_tokens"]
            prefill_tokens = sum(x["prompt"] for x in adds)
            decoded = sum(x["budget"] - 1 for x in adds)
            minimum = 3 * (prefill_tokens + decoded)
            assert real_tokens == logical_tokens, (detail, real_tokens, logical_tokens)
            visits = logical_tokens["core"]
            assert visits >= minimum, (detail, visits, minimum)
            checks.append(
                dict(
                    **detail,
                    arrivals=len(adds),
                    releases=len(released),
                    first_decode_before_commit=sum(len(x["d_hits"]) for x in calls),
                    blocked_core_violations=sum(len(x["bad_core"]) for x in calls),
                    preemptions=len(preempts),
                    preemptions_with_history_retained=sum(x["preserved"] for x in preempts),
                    scheduled_prompt_tokens=prefill_tokens,
                    useful_decode_tokens=decoded,
                    required_core_token_visits=minimum,
                    executed_core_token_visits=visits,
                    extra_core_token_visits=visits - minimum,
                    rank_trace_equal=True,
                )
            )
    return stats, checks


def sampled_metrics(p):
    text = p.read_text()

    def val(k):
        a = re.findall(r"^vllm:" + re.escape(k) + r"(?:\{[^}]*\})?\s+([0-9eE+.\-]+)", text, flags=re.M)
        return sum(map(float, a)) if a else None

    return [
        val(k)
        for k in (
            "num_preemptions_total",
            "request_queue_time_seconds_sum",
            "request_queue_time_seconds_count",
            "num_requests_running",
            "num_requests_waiting",
        )
    ]


def scrape(folder):
    table = []
    for p in sorted(folder.glob("*/config.json")):
        config = read(p)
        d = p.parent
        if config["profile"] != "performance":
            continue
        lastp = 0.0
        lastt = 0.0
        lastn = 0.0
        stages = []
        if config["names"]:
            stages.extend(
                [
                    ("custom-warmup" if i < 0 else "custom-round", i, d / f"rep{i}.metrics")
                    for i in (-1, 0, 1, 2)
                ]
            )
        if config["community"]:
            stages.extend([(k, i, d / f"{k}-r{i + 1}" / "metrics.txt") for i in range(3) for k in W])
        for workload, i, fn in stages:
            pp, qt, qn, r, w = sampled_metrics(fn)
            assert pp is None or pp >= lastp
            increase = None if pp is None else pp - lastp
            dtime = None if qt is None else qt - lastt
            qcount = None if qn is None else qn - lastn
            table.append(
                dict(
                    phase=config["phase"],
                    arm=config["arm"],
                    stage=workload,
                    rep=i,
                    includes_warmup=workload in W or i < 0,
                    preemption_count_delta=increase,
                    queue_observations_delta=qcount,
                    server_queue_mean_ms=dtime * 1000 / qcount
                    if qcount and dtime is not None
                    else None,
                    running_at_scrape=r,
                    waiting_at_scrape=w,
                )
            )
            lastp, lastt, lastn = pp or lastp, qt or lastt, qn or lastn
    return table


def historical(path):
    """Check manifests for the same-request comparison. Keep each campaign distinct."""
    out = []
    current = load(path / "windows.csv")
    for sid, folder in [("01", "tp2"), ("02", "retest"), ("03", "pr4")]:
        raw = load(path.parent / folder / "windows.csv")
        for phase, ref in [
            ("main", "main"),
            ("tight", "tight"),
            ("reverse", "reverse" if sid == "03" else "main"),
            ("tight_reverse", "reverse"),
        ]:
            for name in ("pressure", "arrivals", "V8", "CB8", "Mixed-C8"):
                for a in ("F", "G1", "G2", "G3"):
                    group = sorted(
                        [
                            x
                            for x in raw
                            if x["phase"] == phase and x["arm"] == a and x["workload"] == name
                        ],
                        key=lambda z: int(z["rep"]),
                    )
                    if not group:
                        continue
                    match = sorted(
                        [
                            x
                            for x in current
                            if x["phase"] == ref and x["arm"] == a and x["workload"] == name
                        ],
                        key=lambda z: int(z["rep"]),
                    )
                    if not match and phase == "tight_reverse":
                        match = sorted(
                            [
                                x
                                for x in current
                                if x["phase"] == "tight" and x["arm"] == a and x["workload"] == name
                            ],
                            key=lambda z: int(z["rep"]),
                        )
                    if not match:
                        continue
                    assert len(group) == len(match) == 3 and [x["input_sha"] for x in group] == [
                        x["input_sha"] for x in match
                    ]
                    out.append(
                        dict(
                            study=sid,
                            phase=phase,
                            blocks=1536
                            if phase.startswith("tight") or (phase == "reverse" and sid == "03")
                            else 3072,
                            workload=name,
                            arm=a,
                            revision=group[0]["revision"],
                            **{
                                k: med(group, k)
                                for k in (
                                    "output_tps",
                                    "short_ttft_p95_ms",
                                    "long_ttft_p95_ms",
                                    "tpot_p95_ms",
                                    "itl_p95_ms",
                                    "ttft_p95_ms",
                                    "long_e2e_p95_ms",
                                    "short_e2e_p95_ms",
                                )
                            },
                        )
                    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("destination", nargs="?", type=Path, default=ROOT)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    counts, checks = actual(args.runs)
    assert len(checks) == 48
    emit(args.destination / "stage-counts.csv", counts)
    emit(args.destination / "releases.csv", checks)
    emit(args.destination / "metrics-deltas.csv", scrape(args.runs))
    emit(args.destination / "retests.csv", historical(args.destination))
    print(len(checks), "traces checked")
