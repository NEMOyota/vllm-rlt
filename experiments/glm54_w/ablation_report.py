"""Ablation comparisons. No acceptance threshold or throughput claims from synthetic data."""

from __future__ import annotations

import math
from statistics import median

from . import ablation_plan as ap
from . import measure, plan, prefill_probe, report, route_report


def ratios(a, b):
    result = {}
    for key in report.METRICS:
        x, y = a.get(key), b.get(key)
        if not x or not y:
            result[key] = None
        else:
            result[key] = round(y / x if key == "tok_s" else x / y, 5)
    return result


def _verify_prefill(job, key, counts):
    topic, arm = job["topic"], job["arm"]
    allowed = {ap.layout_key(r[:3]) for r in ap.layouts(topic, arm)}
    if any(
        k.startswith("prefill/") and v and k.rsplit("/", 1)[0] not in allowed
        for k, v in counts.items()
    ):
        return "unexpected_prefill_replay"
    if counts.get("route_gap"):
        return "route_gap"
    target = ap.layout_key(ap.TARGETS[key])
    if target not in allowed:
        return None
    hits = [counts.get(f"{target}/{s}", 0) for s in measure.STAGES]
    if not any(hits):
        return "target_not_observed"
    if not min(hits):
        return "partial_target"
    for wave in job["cases"][key].get("waves", []):
        if wave.get("target_hits") is None:
            return "wave_counter_gap"
        if not min(wave["target_hits"]):
            return "intermittent_target"
    if key in (ap.RAGGED.key, ap.PADDED.key) and not counts.get(target + "/padding"):
        return "padding_not_observed"
    return None


def verify(job, key):
    """Separate configuration evidence from proof that an optimization ran."""
    topic, arm = job["topic"], job["arm"]
    active = arm != "control"
    counts = job["cases"][key].get("counts")
    if counts is None:
        return "missing_counters"
    if topic in ap.V3:
        return _verify_prefill(job, key, counts)
    if topic in ("fcfs", "stream"):
        state = job.get("policy") or {}
        if state.get("prefer_running_core") is not active or state.get("core_fcfs") is not active:
            return "policy_unverified"
    if topic == "stream":
        limited = arm in ("limited", "combined")
        fused = arm == "combined"
        if state.get("limit") != (1024 if limited else None):
            return "unexpected_mixed_limit"
        if state.get("combine") is not fused or bool(counts.get("fused_steps")) != fused:
            return "combined_rpc_unverified"
        if bool(counts.get("budget_hits")) != limited:
            return "mixed_budget_unverified"
    if topic in ap.GRAPH_TOPICS:
        target = ap.layout_key(ap.TARGETS[key])
        if not active:
            baseline = ap.layout_key(ap.MIXED_BASE) + "/"
            if any(
                k.startswith("prefill/") and v and not (topic == "mixed" and k.startswith(baseline))
                for k, v in counts.items()
            ):
                return "unexpected_prefill_replay"
        else:
            # A queued request does not guarantee that its batch reached this
            # layout. Record partial coverage separately from four-stage hits.
            hits = [counts.get(f"{target}/{stage}", 0) for stage in measure.STAGES]
            # With two async receipts, Prelude can run alone before Core
            # admits the new prompt alongside existing decodes. Both arms
            # use the same standalone 128-token graph in this case.
            if topic == "mixed" and not any(hits):
                return "no_mixed_replay"
            if topic == "batch" and not hits[0]:
                return "target_prelude_not_hit"
            if not min(hits[1:]):
                return "target_stage_missing"
            if key == ap.RAGGED.key and not counts.get(target + "/padding"):
                return "ragged_padding_not_seen"
    if topic == "chunk" and not any(k.startswith("chunk/") and v for k, v in counts.items()):
        return "no_chunk_observation"
    if topic == "prepared" and active and not counts.get("prepared_promotions"):
        return "no_promotion"
    if topic == "anchors" and bool(counts.get("snapshot/7")) != active:
        return "snapshot_unverified"
    if topic == "hidden":
        avoided = counts.get("consumer_replays", 0) - counts.get("input_copies", 0)
        if bool(counts.get("linked")) != active or (active and avoided <= 0):
            return "no_link_evidence"
    if topic in ("short", "long"):
        for kind, on in (("first", active), ("suffix", arm == "continuation")):
            hits = [
                sum(counts.get(f"{kind}/{size}/{stage}", 0) for size in (64, 128, 256, 2048))
                for stage in measure.STAGES
            ]
            if on and min(hits) <= 0:
                return kind + "_not_hit"
            if len(set(hits)) != 1:
                return kind + "_partial"
            if not on and any(hits):
                return kind + "_unexpected"
    if topic == "moe":
        flags = job.get("overlap") or {}
        if not flags.get("confirmed") or flags.get("effective") is not active:
            return "moe_setting_unverified"
    if topic == "buckets" and not counts.get("live"):
        return "no_width_evidence"
    return None


def cohort_medians(waves):
    if not waves:
        return None

    def middle(group, metric):
        values = [w[group][metric] for w in waves]
        return round(median(v[0] for v in values), 2) if all(values) else None

    return {
        k: [middle(k, m) for m in ("ttft_ms", "queue_ms", "after_schedule_ms")] for k in waves[0]
    }


def _prefill_side(data):
    """Compact stage vectors in STAGES order. Full histograms stay on the host."""
    hits, routes = {}, {}
    for key, value in (data["counts"] or {}).items():
        if not value:
            continue
        if key.startswith("route/"):
            _, stage, shape, reason = key.split("/")
            routes.setdefault(shape + "/" + reason, [0] * 4)[measure.STAGES.index(stage)] = value
        elif key.startswith("prefill/"):
            _, shape, stage = key.split("/")
            if stage in measure.STAGES:
                hits.setdefault(shape, [0] * 4)[measure.STAGES.index(stage)] = value
    waves = data["waves"]
    result = dict(
        metrics={
            k: round(v, 3) if v is not None else None
            for k, v in data["median"].items()
            if k in report.METRICS
        },
        ttft50_waves=[round(w["ttft50"], 2) for w in waves if w.get("ttft50") is not None],
        preemptions=[w["preemptions"] for w in waves],
        target_hits=[w["target_hits"] for w in waves],
        hits=hits,
        routes=dict(sorted(routes.items(), key=lambda r: (-sum(r[1]), r[0]))[:6]),
    )
    if len(routes) > len(result["routes"]):
        result["omitted_routes"] = len(routes) - len(result["routes"])
    if data["groups"]:
        result["groups"] = cohort_medians(data["groups"])
    if waves and "arrivals_ms" in waves[0]:
        result["arrivals_ms"] = [w["arrivals_ms"] for w in waves]
        result["stream_gaps"] = [w["intervals"] for w in waves]
    return result


def side(job, key):
    data = job["cases"][key]
    if job["topic"] in ap.V3:
        return _prefill_side(data)
    metrics = {
        k: round(v, 3) if v is not None else None
        for k, v in data["median"].items()
        if k in report.METRICS
    }
    counts = data["counts"]
    if counts is not None:
        counts = {k: v for k, v in counts.items() if v or k in ("padding", "input_copies")}
        if counts.get("live"):
            counts["padding_fraction"] = round(
                counts.get("padding", 0) / (counts["live"] + counts.get("padding", 0)), 5
            )
    detail = {}
    if ap.TOPICS[job["topic"]].group == "v2":
        detail["intervals"] = [w["intervals"] for w in data["waves"]]
        if job["topic"] == "mixed":
            detail["new_ttft_ms"] = [w["new_ttft_ms"] for w in data["waves"]]
    return dict(
        metrics=metrics,
        counts=counts,
        **detail,
        groups=cohort_medians(data["groups"]),
        preemptions=[w["preemptions"] for w in data["waves"]],
        tokens=[w["tokens"] for w in data["waves"]],
    )


def comparison_warnings(a, b, session):
    topic = a["topic"]
    if b["topic"] != topic or topic == "cdb":
        raise ValueError("different topics or tensor-only case")
    warnings = []
    if session is not None:
        if session.get("engine_loads") != 1:
            warnings.append("engine_count")
        first, second = (job.get("switch", {}) for job in (a, b))
        if not first.get("workers") or first["workers"] != second.get("workers"):
            warnings.append("worker_change")
        if first.get("residual_states") or second.get("residual_states"):
            warnings.append("residual_states")
    for job in (a, b):
        if job.get("sha") != ap.revision(topic, job["arm"]):
            warnings.append("revision")
        process = session if session is not None else job
        if process.get("release") != "PASS" or process.get("exit") != 0:
            warnings.append("arm_incomplete")
        if job.get("runtime", {}).get("sizes") != (job.get("sizes") or plan.SIZES):
            warnings.append("unexpected_decode_sizes")
        if topic in (*ap.V3, *ap.CAPACITY_TOPICS):
            policy = job.get("policy") or {}
            if not policy.get("prefer_running_core") or policy.get("policy") != "fcfs":
                warnings.append("fcfs_unverified")
            if session is not None:
                actual = job.get("switch", {}).get("allowed", {})
                expected = ap.layouts(topic, job["arm"])
                if actual.get("layouts") != [list(r[:3]) for r in expected] or actual.get(
                    "limits"
                ) != [r[3] if len(r) == 4 else r[0] - r[2] for r in expected]:
                    warnings.append("inventory_gap")
                if topic in ap.PIECEWISE_TOPICS:
                    if topic in ("pw_mix", "pw_budget") and actual.get(
                        "piecewise_scope"
                    ) != ap.pw_scope(topic, job["arm"]):
                        warnings.append("piecewise_scope")
                    expected_pw = list(ap.pw_sizes(topic, job["arm"]))
                    if actual.get("piecewise_sizes") != expected_pw:
                        warnings.append("piecewise_mask")
                    entries = actual.get("breaks_segments", {})
                    if set(entries) != ap.piecewise_inventory(topic) or not all(
                        breaks > 0 and segments > 0 for breaks, segments in entries.values()
                    ):
                        warnings.append("unverified_breaks")
                if topic in ap.CAPACITY_TOPICS and actual.get("row_padding") is not ap.row_padding(
                    topic, job["arm"]
                ):
                    warnings.append("row_padding_unverified")
                if topic == "pure" and actual.get("multi_padding") is not (job["arm"] == "padded"):
                    warnings.append("multi_padding_unverified")
            if topic in ap.CAPACITY_TOPICS:
                if job["runtime"].get("utilization") != 0.96 or not job["runtime"].get(
                    "async_scheduling"
                ):
                    warnings.append("runtime_unverified")
                if "inventory_gap" in job.get("warnings", []):
                    warnings.append("inventory_gap")
        # Route probes report individual boundary outcomes independently of throughput.
        if topic not in ap.ROUTE_TOPICS and (
            tuple(v["n"] for v in job["boundaries"]) != ap.bounds(topic, job["arm"])
            or any(not v.get("dispatch") or not v.get("complete") for v in job["boundaries"])
        ):
            warnings.append("boundary_evidence")
    if not a.get("corpus") or a["corpus"] != b.get("corpus"):
        warnings.append("corpus")
    if not a.get("runtime") or not b.get("runtime"):
        warnings.append("missing_runtime")
    for k in a.get("runtime", {}).keys() | b.get("runtime", {}).keys():
        if k == "sizes" and topic in ("buckets", "decode"):
            continue
        if a.get("runtime", {}).get(k) != b.get("runtime", {}).get(k):
            warnings.append("different_" + k)
    return warnings


def compare(a, b, *, session=None):
    warnings = comparison_warnings(a, b, session)
    topic = a["topic"]
    result = {}
    for key in ap.cases(topic, b["arm"]):
        if key not in ap.cases(topic, a["arm"]):
            continue
        if any(key not in r.get("cases", {}) for r in (a, b)):
            result[key] = {"status": "MISSING"}
            continue
        x, y = a["cases"][key], b["cases"][key]
        reasons = list(warnings)
        if x["inputs"] != y["inputs"]:
            reasons.append("different_prompts")
        if x["work"] != y["work"]:
            reasons.append("unequal_output_work")
        if topic == "chunk":

            def chunks(data):
                return {
                    k: v for k, v in (data["counts"] or {}).items() if k.startswith("chunk/") and v
                }

            if chunks(x) == chunks(y):
                reasons.append("unchanged_chunk_histogram")
        if a["waves"] != b["waves"] or any(len(v["waves"]) != a["waves"] for v in (x, y)):
            reasons.append("wave_count")
        if (
            topic == "prompt"
            and b["arm"] == "active"
            and key == ap.W2
            and not any(k.startswith("prefill/") and v for k, v in (y.get("counts") or {}).items())
        ):
            reasons.append("no_small_graph_hit")
        for job in (a, b):
            reasons.extend(job["cases"][key]["issues"])
            evidence = verify(job, key)
            if evidence:
                reasons.append(evidence)
        r = ratios(x["median"], y["median"])
        if None in r.values():
            reasons.append("missing_metric")
        result[key] = dict(
            status="DIAGNOSTIC" if reasons else "MATCHED",
            notes=sorted(set(reasons)),
            same_outputs=x["outputs"] == y["outputs"],
            ratios=r,
            a=side(a, key),
            b=side(b, key),
        )
        if x.get("first") and y.get("first"):
            result[key]["same_first"] = x["first"] == y["first"]
        if topic == "prompt" and key == ap.W2 and b["arm"] == "active":
            result[key]["target"] = "small_layouts_only"
        elif topic in ap.GRAPH_TOPICS:
            target = ap.layout_key(ap.TARGETS[key])
            result[key]["target"] = target
            result[key]["target_stages"] = [
                s for s in measure.STAGES if (y.get("counts") or {}).get(f"{target}/{s}")
            ]
        if topic in ap.V3:
            if key != ap.W2 and x["inputs"] == y["inputs"]:
                # Optional correctness samples are independent of the timed waves.
                try:
                    result[key]["repeats"] = prefill_probe.compare(a, b, key)
                except (KeyError, TypeError, IndexError, ValueError, ArithmeticError) as exc:
                    result[key]["repeats"] = dict(status="REVIEW", error=type(exc).__name__)
            if topic == "overlap":

                def arrivals(data):
                    return median(median(w["arrivals_ms"]) for w in data["waves"])

                old, new = arrivals(x), arrivals(y)
                result[key]["arrival_speedup"] = round(old / new, 4) if new else None
    return dict(a=a["arm"], b=b["arm"], cases=result)


def unpaired_metrics(topic, jobs):
    """Salvage only known case medians when pair evidence cannot be assembled."""

    def mapping(obj, *path):
        for name in path:
            if not isinstance(obj, dict):
                return {}
            obj = obj.get(name)
        return obj if isinstance(obj, dict) else {}

    arms = mapping(jobs, "resident", "results") or jobs
    out = {}
    for arm in ap.TOPICS[topic].arms:
        for key in ap.cases(topic, arm):
            values = mapping(arms, arm, "cases", key, "median")
            if not values:
                continue
            out.setdefault(arm, {})[key] = {
                k: value
                for k, value in values.items()
                if k in report.METRICS and type(value) in (int, float) and math.isfinite(value)
            }
    return out


def summarize(topic, jobs):
    scope = "synthetic" if topic == "cdb" else "exploratory"
    out = dict(topic=topic, scope=scope, arms={}, pairs=[])
    session = jobs.get("resident")
    if session is not None:
        # Release, engine startup and device sampling belong to the session,
        # not to either side of the comparison.
        out["session"] = {
            k: session[k]
            for k in (
                "sha",
                "status",
                "phase",
                "error_type",
                "engine_loads",
                "load_s",
                "elapsed_s",
                "sampled_peak_mib",
                "hbm",
                "release",
                "exit",
            )
            if k in session
        }
        jobs = session.get("results", {})
    for arm, j in jobs.items():
        out["arms"][arm] = {
            k: j[k]
            for k in (
                "sha",
                "status",
                "warnings",
                "release",
                "exit",
                "elapsed_s",
                "policy",
                "switch",
                "overlap",
                "calibration",
                "synthetic",
                "sampled_peak_mib",
                "hbm",
                "peaks",
                "waves",
                "error_type",
                "phase",
            )
            if k in j
        }
        runtime = j.get("runtime", {})
        out["arms"][arm]["runtime"] = {
            k: runtime.get(k)
            for k in (
                "kv_blocks",
                "kv_tokens",
                "sizes",
                "topology",
                "async_scheduling",
                "mode",
                "utilization",
            )
            if k in runtime
        }
        if j.get("boundaries"):
            out["arms"][arm]["boundaries"] = [
                [
                    r["n"],
                    r.get("dispatch"),
                    r.get("complete"),
                    round(r["ttft_ms"], 2) if "ttft_ms" in r else None,
                ]
                for r in j["boundaries"]
            ]
    if topic == "decode":
        from . import decode_report

        return decode_report.summarize(out, jobs, session or {})
    if topic == "reuse":
        from . import reuse_report

        return reuse_report.summarize(out, jobs, session or {})
    if topic in ap.CAPACITY_TOPICS:
        from . import capacity_report

        return capacity_report.summarize(out, jobs)
    if topic == "routes":
        out.update(route_report.summarize(jobs.get("active", {})))
        return out
    if topic == "cdb":
        return out
    arms = [a for a in ap.TOPICS[topic].arms if a != "poison"]
    for left, right in zip(arms, arms[1:]):
        if all(jobs.get(arm, {}).get("runtime") for arm in (left, right)):
            item = compare(jobs[left], jobs[right], session=session)
            if topic == "anchors" and not jobs.get("poison", {}).get("synthetic", {}).get(
                "checked"
            ):
                for row in item["cases"].values():
                    if row["status"] != "MISSING":
                        row["status"] = "DIAGNOSTIC"
                        row["notes"].append("poison_unverified")
            if ap.bounds(topic, left) and ap.bounds(topic, right):
                item["boundary_output_matches"] = [
                    x["outputs"] == y["outputs"]
                    if x.get("outputs") and y.get("outputs") and x["n"] == y["n"]
                    else None
                    for x, y in zip(jobs[left]["boundaries"], jobs[right]["boundaries"])
                ]
            out["pairs"].append(item)
    return out
