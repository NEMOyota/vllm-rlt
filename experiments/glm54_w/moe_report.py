"""Small host-side P13/P15 evidence. Keep activation and numerical drift separate."""

from __future__ import annotations

from collections import defaultdict

from . import ablation_plan as ap
from . import ablation_report as ar
from . import measure, npu_inventory, report

RANKS = list(range(npu_inventory.DEVICE_COUNT))
STAGES = measure.STAGES


def _histogram(rows, tokens):
    """Reconstruct a single global histogram for replicated or TP-sharded routing."""
    shapes = [r["shape"] for r in rows]
    hist = [r["bins"] for r in rows]
    size = len(hist[0])
    if (
        not size
        or len({k for _, k in shapes}) != 1
        or any(
            len(b) != size or min(b) < 0 or sum(b) != n * k or min(n, k) <= 0
            for b, (n, k) in zip(hist, shapes)
        )
    ):
        raise ValueError("invalid_histogram")
    if all(n == tokens for n, _ in shapes):
        if any(b != hist[0] for b in hist):
            raise ValueError("inconsistent_replicas")
        total = hist[0]
    elif sum(n for n, _ in shapes) == tokens:
        total = list(map(sum, zip(*hist)))
    else:
        raise ValueError("padded_or_missing_rows")
    if sorted(i for row in rows for i in row["owned"]) != list(range(size)):
        raise ValueError("expert_ownership")
    return total


def loads(rows, tokens):
    """Merge TP shards once, then merge split cohorts for each logical layer.

    Indices are zero-based within a stage. Keep the full histograms in load.json;
    report per-rank counts and the most skewed layers, including both Core passes.
    """
    rows = sorted(rows, key=lambda r: r["rank"])
    if [r["rank"] for r in rows] != RANKS or any(r["gaps"] for r in rows):
        raise ValueError("incomplete_rank_probe")
    calls = len(rows[0]["layers"])
    if not calls or any(len(r["layers"]) != calls for r in rows):
        raise ValueError("incomplete_layers")
    layers = {}
    indices = defaultdict(int)
    for group in zip(*(r["layers"] for r in rows)):
        first = group[0]
        stage = first["stage"]
        if stage not in STAGES or any(
            (g["stage"], g.get("layer"), g.get("tokens"))
            != (stage, first.get("layer"), first.get("tokens"))
            for g in group
        ):
            raise ValueError("inconsistent_stages")
        index = first.get("layer", indices[stage])
        indices[stage] += 1
        width = first.get("tokens", tokens)
        counts = _histogram(group, width)
        ownership = [g["owned"] for g in group]
        key = stage, index
        n, bins, owners = layers.get(key, (0, [0] * len(counts), ownership))
        if owners != ownership or len(bins) != len(counts):
            raise ValueError("ownership_changed")
        layers[key] = n + width, list(map(sum, zip(bins, counts))), owners
    if any(r.get("expected_calls") not in (None, len(layers)) for r in rows):
        raise ValueError("incomplete_layers")
    result = {}
    for (stage, index), (n, bins, owners) in layers.items():
        if n != tokens:
            raise ValueError("incomplete_cohort")
        load = [sum(bins[i] for i in owned) for owned in owners]
        peak = max(bins)
        dest = result.setdefault(stage, dict(calls=0, per_rank=[0] * len(RANKS), peak_expert=0))
        dest["calls"] += 1
        dest["per_rank"] = list(map(sum, zip(dest["per_rank"], load)))
        if peak > dest["peak_expert"]:
            dest.update(
                peak_expert=peak,
                hottest_layer=index,
                hottest_expert=bins.index(peak),
                expert_max_over_mean=round(len(bins) * peak / sum(bins), 4),
            )
        ratio = len(load) * max(load) / sum(load)
        if ratio > dest.get("worst_rank_ratio", 0):
            dest.update(
                worst_rank_ratio=round(ratio, 4),
                worst_layer=index,
                worst_rank=load.index(max(load)),
            )
    if set(result) != set(STAGES):
        raise ValueError("missing_stage")
    for stage in result.values():
        vector = stage["per_rank"]
        stage["max_over_mean"] = round(len(vector) * max(vector) / sum(vector), 4)
    return result


def replay(counts):
    routes = defaultdict(lambda: [0] * len(STAGES))
    for key, n in (counts or {}).items():
        if n and key.startswith("moe/"):
            _, kind, width, path, stage = key.split("/")
            routes[f"{kind}/{width}/{path}"][STAGES.index(stage)] += n
    return dict(routes)


def activation(job, routes):
    """Never promote a request for mode 2 or normalized mode 1 to a MegaMoE hit."""
    cfg = job.get("moe") or {}
    arm = job.get("treatment", job["arm"])
    if job.get("topic") == "p15":
        spec = ap.P15_ARMS[job["arm"]]
        if arm != spec.treatment or tuple(job.get("hccl", ())) != spec.hccl:
            return "treatment_mismatch"
        if cfg.get("hccl_env") != list(map(str, spec.hccl)):
            return "hccl_unverified"
    if cfg.get("policy") != "fcfs" or cfg.get("prefer_running_core") is not True:
        return "policy_unverified"
    overlap = cfg.get("multistream_overlap_shared_expert")
    if arm == "shared":
        if overlap is not True or cfg.get("enable_fused_mc2") != 0:
            return "shared_disabled"
        if not cfg.get("shared_modules") or cfg["shared_modules"] != cfg["multistream_modules"]:
            return "shared_modules_unverified"
    elif overlap is not False or cfg.get("multistream_modules"):
        return "overlap_unverified"
    if arm == "mega":
        hits = [v for k, v in routes.items() if k.startswith("decode/") and k.endswith("/mega")]
        if (
            cfg.get("enable_fused_mc2") not in (1, 2)
            or cfg.get("_megamoe_supported") is not True
            or not any(min(v) > 0 for v in hits)
        ):
            return "no_mega_decode"
    elif cfg.get("enable_fused_mc2") != 0:
        return "unexpected_fusion"
    if not any(k.startswith("decode/") and min(v) > 0 for k, v in routes.items()):
        return "decode_unverified"
    return "verified"


def drift(a, b):
    if not a or not b or len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return None
    changes = [i for x, y in zip(a, b) for i, (u, v) in enumerate(zip(x, y)) if u[0] != v[0]]
    return dict(changed=len(changes), tokens=sum(map(len, a)), first_pos=min(changes, default=None))


def compact(job):
    hbm = job.get("hbm", {})
    runtime = job.get("runtime", {})
    rep = job.get("repeat", [])
    result = dict(
        status=job.get("status"),
        reason=job.get("reason", job.get("error_type")),
        treatment=job.get("treatment", job["arm"]),
        hccl=job.get("hccl"),
        loads=job.get("engine_loads", 0),
        release=job.get("release"),
        exit=job.get("exit"),
        source=job.get("corpus", {}).get("source"),
        config=job.get("moe"),
        kv=[runtime.get(k) for k in ("kv_blocks", "kv_tokens", "utilization")],
        hbm={
            k: hbm.get(k)
            for k in (
                "status",
                "verified_ranks",
                "sampled_board_min",
                "sampled_device_min",
                "retry_ranks",
                "graph_mib",
            )
        },
        repeat=drift(*rep) if len(rep) == 2 else None,
        warnings=job.get("warnings", []),
        elapsed_s=job.get("elapsed_s"),
        sampled_peak_mib=max(job.get("sampled_peak_mib") or [], default=None),
        peak_allocated_mib=max(job.get("peaks") or [], default=None),
        cases={},
    )
    for key, case in job.get("cases", {}).items():
        wave = case["waves"][0]
        routes = replay(case.get("counts"))
        result["cases"][key] = dict(
            metrics=[
                round(case["median"][k], 4) if case["median"].get(k) is not None else None
                for k in report.METRICS
            ],
            preemptions=wave.get("preemptions"),
            intervals=wave.get("intervals"),
            activation=activation(job, routes),
            hits=routes,
            issues=case.get("issues", []),
        )
    return result


def compare(left, right, arms):
    def revision_job(job):
        return dict(job, arm=job["treatment"]) if job.get("joint") else job

    warnings = ar.comparison_warnings(revision_job(left), revision_job(right), session=None)
    for job in (left, right):
        if job.get("hbm", {}).get("status") != "NO_OOM_OBSERVED":
            warnings.append("hbm")
    a, b = left["arm"], right["arm"]
    pair = dict(a=a, b=b, cases={})
    if left.get("repeat") and right.get("repeat"):
        pair["repeat_cross"] = drift(left["repeat"][0], right["repeat"][0])
    for key, x in left["cases"].items():
        y = right["cases"].get(key)
        if not y:
            continue
        gaps = [*warnings, *x["issues"], *y["issues"]]
        if x["inputs"] != y["inputs"] or x["work"] != y["work"]:
            gaps.append("work_mismatch")
        for arm in (a, b):
            flag = arms[arm]["cases"][key]["activation"]
            if flag != "verified":
                gaps.append(flag)
        pair["cases"][key] = dict(
            status="DIAGNOSTIC" if gaps else "MATCHED",
            gaps=sorted(set(gaps)),
            ratios=ar.ratios(x["median"], y["median"]),
            same_first=x["first"] == y["first"],
            same_outputs=x["outputs"] == y["outputs"],
        )
    return pair


def summarize(jobs):
    arms = {a: compact(j) for a, j in jobs.items()}
    pairs = []
    topic = next(iter(jobs.values())).get("topic", "p13") if jobs else "p13"
    joint = any(j.get("joint") for j in jobs.values())
    expected = ("control", "candidate") if joint else ap.TOPICS[topic].arms
    # Compare each factor at both levels of the other, then the joint effect.
    contrasts = (
        (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"))
        if topic == "p15"
        else [("control", name) for name in expected[1:]]
    )
    for a, b in contrasts:
        if jobs.get(a, {}).get("cases") and jobs.get(b, {}).get("cases"):
            pairs.append(compare(jobs[a], jobs[b], arms))
    complete = set(jobs) == set(expected) and all(
        j["status"] == "COLLECTED"
        and j["release"] == "PASS"
        and j["loads"] == 1
        and j["exit"] == 0
        and set(j["cases"]) == set(ap.TOPICS[topic].cases)
        and all(c["activation"] == "verified" for c in j["cases"].values())
        for j in arms.values()
    )
    return dict(
        topic="p15" if joint else topic,
        engine_loads=sum(a["loads"] for a in arms.values()),
        verified_cases={
            a: sum(c["activation"] == "verified" for c in arm["cases"].values())
            for a, arm in arms.items()
        },
        scope="exploratory",
        status="COLLECTED" if complete else "REVIEW",
        product=ap.PINS[topic],
        stage_order=STAGES,
        metric_order=report.METRICS,
        arms=arms,
        pairs=pairs,
    )
