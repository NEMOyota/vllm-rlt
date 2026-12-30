"""Compact CPU report. Keep timing, route evidence and output drift separate."""

from __future__ import annotations

from itertools import combinations
from statistics import median

from . import ablation_plan as ap
from . import ablation_report as ar
from . import measure, prefill_probe, pw_mix, report, route_report

STAGES = measure.STAGES
OPTIONAL_ERRORS = (KeyError, ValueError, TypeError, IndexError, ArithmeticError, AttributeError)


def _vector(values):
    return [round(values[k], 4) if values.get(k) is not None else None for k in report.METRICS]


def _pw_hits(counts, size):
    key = ap.piecewise_key(size)
    return [counts.get(f"{key}/{stage}", 0) for stage in STAGES]


def _pw_totals(counts, sizes):
    return [sum(counts.get(f"{ap.piecewise_key(n)}/{s}", 0) for n in sizes) for s in STAGES]


def _hits(counts, topic, arm, case=None):
    """Count actual replays enabled by this arm, excluding the shared baseline."""
    if topic == "pw_mix":
        return pw_mix.added(counts, arm, case)
    if topic in ap.SPLIT_TOPICS:
        arms = ap.TOPICS[topic].arms
        index = arms.index(arm)
        previous = ap.PIECEWISE_MASKS[arms[index - 1]] if index else ()
        return _pw_totals(counts, set(ap.PIECEWISE_MASKS[arm]) - set(previous))
    hits = dict.fromkeys(STAGES, 0)
    if arm == "padded":
        for name, n in counts.items():
            if not n or not name.startswith("shape/"):
                continue
            _, stage, reason, d, lengths, _, _ = name.split("/")
            # A single-query suffix is shared with B. Only count a new
            # multi-query suffix or physical row padding as a D treatment.
            tail = topic == "pure" and reason == "padded" and d == "0" and "," in lengths
            if reason == "row_padded" or tail:
                hits[stage] += n
    else:
        arms = ap.TOPICS[topic].arms
        if arm != arms[0]:
            previous = arms[arms.index(arm) - 1]
            added = set(ap.layouts(topic, arm)) - set(ap.layouts(topic, previous))
            for row in added:
                for stage in STAGES:
                    hits[stage] += counts.get(ap.layout_key(row[:3]) + "/" + stage, 0)
    return list(hits.values())


def _pure_counts(counts, arm, issues):
    """Separate naturally mixed arrivals from eligible fresh prompt groups."""
    exact = suffix = rows = mixed = fallback = 0
    for name, n in counts.items():
        if not n or not name.startswith("shape/"):
            continue
        _, stage, reason, d, lengths, fresh, bucket = name.split("/")
        prompts = lengths.count(",") + 1
        if bucket != "-":
            if int(d) or int(fresh) != prompts:
                issues.append("non_fresh_replay")
            if prompts > 1 and reason != "exact" and arm != "padded":
                issues.append("unexpected_multi_padding")
        if stage != "prelude":
            continue
        if int(d):
            mixed += n
        elif prompts > 1 and int(fresh) == prompts:
            if bucket == "-":
                fallback += n
            elif reason == "exact":
                exact += n
            elif reason == "row_padded":
                rows += n
            else:
                suffix += n
    return [exact, suffix, rows, fallback, mixed]


def _intervals(waves, *, detailed=False):
    intervals = [wave["intervals"] for wave in waves]
    for kind in ("itl_ms", "event_gap_ms"):
        if all(values.get(kind) for values in intervals):
            keys = ("p50", "p95", "p99", "max") if detailed else ("p95", "p99", "max")
            result = {kind: [round(median(w[kind][p] for w in intervals), 2) for p in keys]}
            if detailed:
                result["gaps"] = [
                    sum(w["gaps"] for w in intervals),
                    sum(w["coalesced"] for w in intervals),
                    sum(w[kind]["over_500"] for w in intervals),
                    sum(w[kind]["over_1000"] for w in intervals),
                ]
            return result
    return {}


def _piecewise(point, data, case, arm, coverage):
    """Attribute only measured deltas. FULL and Eager groups stay in the denominator."""
    counts = data["counts"]
    enabled = ap.PIECEWISE_MASKS[arm]
    # C inherits B's smaller widths. Only 2048 is new, but all count toward coverage.
    piecewise = _pw_totals(counts, ap.PIECEWISE_SIZES)
    groups = [coverage["coverage"][s]["groups"] for s in STAGES]
    point["full_hits"] = [h - n for h, n in zip(point["stage_hits"], piecewise)]
    point["eager_groups"] = [total - hits for hits, total, _ in groups]
    point["replay_pct"] = [pct for _, _, pct in groups]
    point["pw_live_padding"] = [
        sum(counts.get(f"{ap.piecewise_key(n)}/{field}", 0) for n in ap.PIECEWISE_SIZES)
        for field in ("live", "padding")
    ]
    if piecewise != coverage["reasons"].get("piecewise", [0] * len(STAGES)):
        point["issues"].append("piecewise_route_mismatch")
    if case in ap.SPLIT_PROBES:
        # A controlled cohort must reach the same intended width at every stage
        # in every timed wave. A hit elsewhere cannot satisfy the probe.
        wanted = int(case.width in enabled)
        for wave in data["waves"]:
            dispatch = wave.get("dispatch") or {}
            if (
                any(point["full_hits"])
                or (
                    case in ap.PROFILE_PROBES
                    and not route_report.profile_route_matches(dispatch, case, arm)
                )
                or _pw_hits(dispatch, case.width) != [wanted] * len(STAGES)
                or _pw_totals(dispatch, ap.PIECEWISE_SIZES) != [wanted] * len(STAGES)
            ):
                point["issues"].append("split_not_isolated")
                break
    if case.key in (ap.W1, "Equal-C2-N2") and (any(piecewise) or not all(point["full_hits"])):
        point["issues"].append("full_control_missed")
    if not enabled:
        return

    def pct(hit, total):
        return round(100 * hit / total, 2) if total else None

    buckets = point["pw_by_size"] = {}
    for size in ap.PIECEWISE_SIZES:
        key = ap.piecewise_key(size)
        vector = _pw_hits(counts, size)
        # Keep zero-hit buckets visible on natural workloads. Controlled probes
        # report only the targeted bucket and any unexpected hits.
        if case.key not in ap.PIECEWISE_TRAFFIC and not any(vector):
            if case not in ap.SPLIT_PROBES or size != case.width:
                continue
        requests = coverage.get("pw_requests", {}).get(size, 0)
        live = counts.get(key + "/live", 0)
        used = [w for w in data["waves"] if any(_pw_hits(w.get("dispatch") or {}, size))]
        free = [w.get("post_wave_free_mib") for w in used]
        buckets[str(size)] = dict(
            hits=vector,
            group_pct=[pct(h, g[1]) for h, g in zip(vector, groups)],
            requests=requests,
            request_pct=pct(requests, data["requests"]),
            live=live,
            token_pct=pct(live, data["input_tokens"]),
            pad=counts.get(key + "/padding", 0),
            waves=len(used),
            post_wave_min_mib=min(free) if free and None not in free else None,
        )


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
        adaptive = job["topic"] == "adaptive"
        fixed_window = job["topic"] in ap.WINDOW_TOPICS
        detailed = adaptive or fixed_window
        point.update(_intervals(waves, detailed=detailed))
        if detailed and "itl_ms" not in point:
            point["issues"].append("coalesced_events" if "event_gap_ms" in point else "missing_itl")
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
        # A preemption may replay prompt tokens. Keep the input discrepancy visible
        # and account for physical work only if the graph deltas also reconcile.
        if (
            fixed_window
            and coverage["issues"] == ["input_mismatch"]
            and any(n and n > 0 for n in point["preemptions"])
        ):
            actual_requests, actual_tokens = coverage["observed_input"]
            point["input_accounting"] = dict(
                logical=[data["requests"], data["input_tokens"]],
                observed=[actual_requests, actual_tokens],
            )
            if actual_requests >= data["requests"] and actual_tokens >= data["input_tokens"]:
                point["issues"].append("input_mismatch")
                coverage = route_report._coverage(
                    counts, job["layouts"], actual_requests, actual_tokens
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
                if reason not in ("exact", "padded", "row_padded", "piecewise") and v[0]
            }
            if job["topic"] not in ap.BUDGET_TOPICS:
                point["added_hits"] = _hits(counts, job["topic"], arm, ap.CASES[key])
            if job["topic"] in ap.V5 and arm in ("mixed", "padded"):
                hot = {}
                for layout in ap.capacity.HOT:
                    name = ap.layout_key(layout)
                    vector = [counts.get(name + "/" + stage, 0) for stage in STAGES]
                    if any(vector):
                        hot[name.split("/")[1]] = vector
                if hot:
                    point["hot"] = hot
            if job["topic"] in ap.SPLIT_TOPICS:
                _piecewise(point, data, ap.CASES[key], arm, coverage)
            elif job["topic"] in ap.MIXED_PW_TOPICS:
                pw_mix.describe(point, data, ap.pw_scope(job["topic"], arm), coverage)
                if job["topic"] in ap.BUDGET_TOPICS:
                    pw_mix.describe_budget(
                        point,
                        data,
                        arm,
                        coverage,
                        adaptive=adaptive,
                        window_arms=ap.WINDOW_ARMS.get(job["topic"]),
                    )
            elif job["topic"] == "pure":
                point["multi"] = _pure_counts(counts, arm, point["issues"])
            else:
                point["core1"] = [
                    counts.get("core1/" + k, 0)
                    for k in ("decode", "equal_rows", "reused_keys", "bound", "gap")
                ]
            allowed = {ap.layout_key(r[:3]) for r in ap.layouts(job["topic"], arm)}
            if job["topic"] in ap.PIECEWISE_TOPICS:
                allowed.update(map(ap.piecewise_key, ap.pw_sizes(job["topic"], arm)))
            if any(
                n and k.startswith("prefill/") and k.rsplit("/", 1)[0] not in allowed
                for k, n in counts.items()
            ):
                point["issues"].append("unexpected_replay")
            if not ap.row_padding(job["topic"], arm) and "row_padded" in coverage["reasons"]:
                point["issues"].append("unexpected_row_padding")
            if any(w.get("dispatch") is None for w in waves):
                point["issues"].append("missing_wave_evidence")
            elif job["topic"] not in ap.BUDGET_TOPICS:
                # A delayed request can join existing streams only after Prelude.
                start = 1 if ap.followers(ap.CASES[key]) else 0
                point["hit_waves"] = sum(
                    all(_hits(w["dispatch"], job["topic"], arm, ap.CASES[key])[start:])
                    for w in waves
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
    if a["topic"] == "adaptive":
        for job, point in ((a, left), (b, right)):
            if job["arm"] != "baseline" and point.get("scheduler", {}).get("at_limit") == 0:
                reasons.append(job["arm"] + "_cap_not_reached")
    elif a["topic"] in ap.WINDOW_TOPICS:
        reasons.extend(pw_mix.window_notes(left, right, a["arm"], b["arm"], a["topic"]))
        if any(v for p in (left, right) for v in p.get("preemptions", [])):
            reasons.append("preemptions")
    elif a["topic"] == "pw_budget":
        reasons.extend(pw_mix.budget_notes(left, right, b["arm"]))
    elif hits is None:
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
    if a["topic"] == "pw_mix":
        probe_case = ap.pw_probe_arm(ap.CASES[key]) == b["arm"]
    elif a["topic"] in ap.SPLIT_TOPICS:
        probe_case = ap.CASES[key] in ap.SPLIT_PROBES
    else:
        probe_case = key != ap.W2 and key in ap.PROBE_TARGETS
    if probe_case and x["inputs"] == y["inputs"]:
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


def _permutation(job):
    """Restore request order before comparing the two three-prompt probes."""
    repeats = job.get("repeats", {})
    direct = repeats.get(ap.pure_plan.THREE.key, [])
    reverse = repeats.get(ap.pure_plan.REVERSE.key, [])
    if len(direct) != 2 or len(reverse) != 2:
        return {"status": "MISSING"}
    a = [row for run in direct for row in run["rows"]]
    b = [row for run in reverse for row in reversed(run["rows"])]
    return prefill_probe.differences(a, b)


def _boundaries(left, right):
    """Compare identical inputs, including the repeated first probe."""
    x, y = left.get("boundaries", []), right.get("boundaries", [])
    failed, changed = [], []
    for i, n in enumerate(ap.bounds("pure", "single")):
        if i >= min(len(x), len(y)) or not all(
            r.get("n") == n and r.get("dispatch") and r.get("complete") and r.get("outputs")
            for r in (x[i], y[i])
        ):
            failed.append(n)
        elif x[i]["outputs"] != y[i]["outputs"]:
            changed.append(n)
    return dict(missing_or_invalid=failed, different_outputs=changed)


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
    if topic in ("pure", *ap.PIECEWISE_TOPICS):
        out.pop("core1_order")
    if topic in ap.MIXED_PW_TOPICS:
        out["labels"] = dict(zip("ABCDE", arms))
        out["pw_sizes"] = list(ap.capture_sizes(topic))
        out["pw_groups_order"] = ["piecewise_hits", "all_groups"]
        out["pw_by_size_order"] = ["stage_hits", "prelude_prefill", "prelude_decode", "prelude_pad"]
    if topic == "adaptive":
        out["policies"] = ap.policy_plan()
    if topic in ap.WINDOW_TOPICS:
        out["budgets"] = ap.window_plan(topic)
        out["coverage_basis"] = (
            "physical prelude prefill tokens; input discrepancies are diagnostic"
        )
    if topic in ("adaptive", *ap.WINDOW_TOPICS):
        out["gap_order"] = ["p50", "p95", "p99", "max"]
        out["gaps_order"] = ["count", "coalesced_events", "over_500_ms", "over_1000_ms"]
    if topic == "pw_budget":
        out["budgets"] = ap.budget_plan()
        out["pw_enabled"] = {arm: ap.pw_sizes(topic, arm) for arm in arms}
    if topic == "pw_mix":
        out["added_hits_kind"] = (
            "B mixed without tail, C cached tails. Controlled probes count only their target."
        )
    if topic in ap.SPLIT_TOPICS:
        out["labels"] = dict(zip("ABC"[: len(arms)], arms))
        out["added_hits_kind"] = "PIECEWISE widths added since the preceding arm"
        out["pw_enabled"] = {arm: ap.pw_sizes(topic, arm) for arm in arms}
        out["pw_sizes"] = list(ap.capture_sizes(topic))
        out["pw_live_padding_order"] = ["prelude_live_tokens", "prelude_padded_tokens"]
    if topic == "pure":
        out["labels"] = dict(zip("ABCDE", arms))
        out["multi_order"] = ["exact", "tail_pad", "row_pad", "multi_miss", "mixed"]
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
        if topic == "pure" and arm in ("packed", "padded"):
            try:
                dest["permutation"] = _permutation(job)
            except OPTIONAL_ERRORS as e:
                dest["permutation"] = dict(status="REVIEW", error=type(e).__name__)
        points = dest["cases"] = {}
        for key in ap.cases(topic, arm):
            try:
                points[key] = _point(job, key)
            except OPTIONAL_ERRORS as e:
                points[key] = dict(issues=["missing_point:" + type(e).__name__])
            if points[key]["issues"]:
                complete = False
    pairs = combinations(arms, 2) if topic in ap.BUDGET_TOPICS else zip(arms, arms[1:])
    if topic == "p11":
        # All vs A, plus the only pair isolating 1536 graph dispatch.
        pairs = [(arms[0], arm) for arm in arms[1:]] + [("mid", "mid_graph")]
    elif topic == "p12":
        pairs = ap.P12_PAIRS
    for a, b in pairs:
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
        if topic == "pure" and a == "off":
            pair["boundaries"] = _boundaries(left, right)
            if pair["boundaries"]["missing_or_invalid"]:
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
