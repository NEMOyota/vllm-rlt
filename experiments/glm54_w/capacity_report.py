"""V5 compact CPU report. Keep timing, route evidence and output drift separate."""

from __future__ import annotations

from statistics import median

from . import ablation_plan as ap
from . import ablation_report as ar
from . import measure, prefill_probe, report, route_report

STAGES = measure.STAGES
OPTIONAL_ERRORS = (KeyError, ValueError, TypeError, IndexError, ArithmeticError, AttributeError)


def _vector(values):
    return [round(values[k], 4) if values.get(k) is not None else None for k in report.METRICS]


def _hits(counts, topic, arm):
    """Count actual replays enabled by this arm, excluding the shared baseline."""
    hits = dict.fromkeys(STAGES, 0)
    if arm == "padded":
        for name, n in counts.items():
            if name.startswith("shape/") and name.split("/")[2] == "row_padded":
                hits[name.split("/")[1]] += n
    else:
        arms = ap.TOPICS[topic].arms
        if arm != arms[0]:
            previous = arms[arms.index(arm) - 1]
            added = set(ap.layouts(topic, arm)) - set(ap.layouts(topic, previous))
            for row in added:
                for stage in STAGES:
                    hits[stage] += counts.get(ap.layout_key(row[:3]) + "/" + stage, 0)
    return list(hits.values())


def _intervals(waves):
    intervals = [wave["intervals"] for wave in waves]
    for kind in ("itl_ms", "event_gap_ms"):
        if all(values.get(kind) for values in intervals):
            return {
                kind: [
                    round(median(w[kind][p] for w in intervals), 2) for p in ("p95", "p99", "max")
                ]
            }
    return {}


def _point(job, key):
    data = job["cases"][key]
    arm = job["arm"]
    waves = data["waves"]
    counts = data.get("counts") or {}
    point = dict(
        metrics=_vector(data["median"]),
        tokens=[w["tokens"] for w in waves],
        preemptions=[w["preemptions"] for w in waves],
        issues=list(data.get("issues", [])),
    )
    try:
        point.update(_intervals(waves))
        if data.get("groups"):
            point["cohorts"] = ar.cohort_medians(data["groups"])
        if "arrivals_ms" in waves[0]:
            point["arrival_ms"] = round(median(median(w["arrivals_ms"]) for w in waves), 3)
            gaps = [w["intervals"].get("across_arrival_ms") for w in waves]
            if all(gaps):
                point["across_ms"] = round(median(median(g) for g in gaps), 3)
        coverage = route_report._coverage(
            counts, job["layouts"], data["requests"], data["input_tokens"]
        )
        point["issues"].extend(coverage["issues"])
        if not coverage["issues"]:
            totals = coverage["coverage"]
            first = totals["prelude"]
            point["stage_hits"] = [totals[s]["groups"][0] for s in STAGES]
            point["prelude"] = [
                *first["groups"][:2],
                *first["new_requests"][:2],
                *first["prefill_tokens"][:2],
                first["pad_tokens"],
            ]
            point["miss"] = {
                reason: v[0]
                for reason, v in coverage["reasons"].items()
                if reason not in ("exact", "padded", "row_padded") and v[0]
            }
            point["added_hits"] = _hits(counts, job["topic"], arm)
            if arm in ("mixed", "padded"):
                hot = {}
                for layout in ap.capacity.HOT:
                    name = ap.layout_key(layout)
                    vector = [counts.get(name + "/" + stage, 0) for stage in STAGES]
                    if any(vector):
                        hot[name.split("/")[1]] = vector
                if hot:
                    point["hot"] = hot
            point["core1"] = [
                counts.get("core1/" + k, 0)
                for k in ("decode", "equal_rows", "reused_keys", "bound", "gap")
            ]
            allowed = {ap.layout_key(r[:3]) for r in ap.layouts(job["topic"], arm)}
            if any(
                n and k.startswith("prefill/") and k.rsplit("/", 1)[0] not in allowed
                for k, n in counts.items()
            ):
                point["issues"].append("unexpected_replay")
            if arm != "padded" and "row_padded" in coverage["reasons"]:
                point["issues"].append("unexpected_row_padding")
            if any(w.get("dispatch") is None for w in waves):
                point["issues"].append("missing_wave_evidence")
            else:
                # A delayed request can join existing streams only after Prelude.
                start = 1 if ap.followers(ap.CASES[key]) else 0
                point["hit_waves"] = sum(
                    all(_hits(w["dispatch"], job["topic"], arm)[start:]) for w in waves
                )
    except OPTIONAL_ERRORS as e:
        point["issues"].append("invalid_details:" + type(e).__name__)
    return point


def _pair(a, b, key, left, right, warnings):
    x, y = a["cases"][key], b["cases"][key]
    reasons = [*warnings, *left["issues"], *right["issues"]]
    if not x.get("inputs") or x["inputs"] != y.get("inputs"):
        reasons.append("different_prompts")
    if not x.get("work") or x["work"] != y.get("work"):
        reasons.append("unequal_output_work")
    if a["waves"] != b["waves"] or any(
        len(row[k]) != a["waves"] for row in (x, y) for k in ("work", "waves", "first", "outputs")
    ):
        reasons.append("wave_count")
    ratios = ar.ratios(x["median"], y["median"])
    if None in ratios.values():
        reasons.append("missing_metric")
    hits = right.get("added_hits")
    if hits is None:
        reasons.append("unverified_dispatch")
    elif not any(hits):
        reasons.append("no_new_replay")
    elif right.get("hit_waves") != b["waves"]:
        reasons.append("partial_or_intermittent_replay")
    row = dict(
        status="DIAGNOSTIC" if reasons else "MATCHED",
        notes=sorted(set(reasons)),
        ratios=_vector(ratios),
        same_first=x["first"] == y["first"],
        same_outputs=x["outputs"] == y["outputs"],
    )
    if left.get("arrival_ms") and right.get("arrival_ms"):
        row["arrival_ratio"] = round(left["arrival_ms"] / right["arrival_ms"], 4)
    if (
        key != ap.W2
        and (key in ap.TARGETS or key in ap.capacity.TARGETS)
        and x["inputs"] == y["inputs"]
    ):
        try:
            detail = prefill_probe.compare(a, b, key)
            probe = row["probe"] = {"status": detail["status"]}
            if "ab" in detail:
                probe["changed"] = [detail[k]["changed"] for k in ("aa", "bb", "ab")]
                probe["cross"] = detail["ab"]
                if "arrivals_ab" in detail:
                    probe["incoming"] = detail["arrivals_ab"]["changed"]
        except OPTIONAL_ERRORS as e:
            row["probe"] = dict(status="REVIEW", error=type(e).__name__)
    return row


def summarize(out, jobs):
    topic, session = out["topic"], out.get("session")
    out.update(
        metric_order=list(report.METRICS),
        stage_order=list(STAGES),
        prelude_order=[
            "hit_groups",
            "groups",
            "hit_requests",
            "requests",
            "hit_tokens",
            "tokens",
            "padding",
        ],
        core1_order=[
            "uniform_decode",
            "adjacent_same_rows",
            "same_key_object",
            "also_packed_and_attn",
            "gap",
        ],
        gap_order=["p95", "p99", "max"],
        cohort_order=["ttft50", "queue50", "after_schedule50"],
    )
    arms = ap.TOPICS[topic].arms
    complete = True
    for arm in arms:
        dest = out["arms"].setdefault(arm, {})
        job = jobs.get(arm, {})
        process = session if session is not None else job
        if (
            process.get("release") != "PASS"
            or process.get("exit") != 0
            or job.get("status") not in ("COLLECTED", "REVIEW")
        ):
            complete = False
        points = dest["cases"] = {}
        for key in ap.cases(topic, arm):
            try:
                points[key] = _point(job, key)
            except OPTIONAL_ERRORS as e:
                points[key] = dict(issues=["missing_point:" + type(e).__name__])
            if points[key]["issues"]:
                complete = False
    for a, b in zip(arms, arms[1:]):
        cases = {}
        pair = dict(a=a, b=b, cases=cases)
        out["pairs"].append(pair)
        try:
            left, right = jobs[a], jobs[b]
            warnings = ar.comparison_warnings(left, right, session)
        except OPTIONAL_ERRORS as e:
            pair["issues"] = ["missing_arm:" + type(e).__name__]
            complete = False
            continue
        if warnings:
            complete = False
        for key in ap.cases(topic, a):
            if key not in ap.cases(topic, b):
                continue
            try:
                cases[key] = _pair(
                    left,
                    right,
                    key,
                    out["arms"][a]["cases"][key],
                    out["arms"][b]["cases"][key],
                    warnings,
                )
            except OPTIONAL_ERRORS as e:
                cases[key] = dict(status="REVIEW", notes=[type(e).__name__])
                complete = False
    out["status"] = "COLLECTED" if complete else "REVIEW"
    return out
