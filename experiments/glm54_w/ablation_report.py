"""Ablation comparisons. No acceptance threshold or throughput claims from synthetic data."""

from __future__ import annotations

from statistics import median

from . import ablation_plan as ap
from . import measure, plan, report


def ratios(a, b):
    result = {}
    for key in report.METRICS:
        x, y = a.get(key), b.get(key)
        if not x or not y:
            result[key] = None
        else:
            result[key] = round(y / x if key == "tok_s" else x / y, 5)
    return result


def verify(job, key):
    """Separate configuration evidence from proof that an optimization ran."""
    topic, arm = job["topic"], job["arm"]
    active = arm != "control"
    counts = job["cases"][key].get("counts")
    if counts is None:
        return "missing_counters"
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


def _groups(waves):
    if not waves:
        return None

    def middle(group, metric):
        values = [w[group][metric] for w in waves]
        return round(median(v[0] for v in values), 2) if all(values) else None

    return {
        k: [middle(k, m) for m in ("ttft_ms", "queue_ms", "after_schedule_ms")] for k in waves[0]
    }


def side(job, key):
    data = job["cases"][key]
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
        groups=_groups(data["groups"]),
        preemptions=[w["preemptions"] for w in data["waves"]],
        tokens=[w["tokens"] for w in data["waves"]],
    )


def compare(a, b, *, session=None):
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
        if tuple(v["n"] for v in job["boundaries"]) != ap.BOUNDS.get(topic, ()) or any(
            not v.get("dispatch") or not v.get("complete") for v in job["boundaries"]
        ):
            warnings.append("boundary_evidence")
    if not a.get("corpus") or a["corpus"] != b.get("corpus"):
        warnings.append("corpus")
    if not a.get("runtime") or not b.get("runtime"):
        warnings.append("missing_runtime")
    for k in a.get("runtime", {}).keys() | b.get("runtime", {}).keys():
        if k == "sizes" and topic == "buckets":
            continue
        if a.get("runtime", {}).get(k) != b.get("runtime", {}).get(k):
            warnings.append("different_" + k)
    result = {}
    for key in ap.TOPICS[topic].cases:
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
        if topic in ap.GRAPH_TOPICS:
            target = ap.layout_key(ap.TARGETS[key])
            result[key]["target"] = target
            result[key]["target_stages"] = [
                s for s in measure.STAGES if (y.get("counts") or {}).get(f"{target}/{s}")
            ]
    return dict(a=a["arm"], b=b["arm"], cases=result)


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
            if topic in ap.BOUNDS:
                item["boundary_output_matches"] = [
                    bool(x.get("outputs") and x["outputs"] == y.get("outputs"))
                    for x, y in zip(jobs[left]["boundaries"], jobs[right]["boundaries"])
                ]
            out["pairs"].append(item)
    return out
