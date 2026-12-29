"""Small host-side feedback. Keep raw per-stage and per-rank counters in WORK."""

from __future__ import annotations

from itertools import combinations

from . import ablation_plan as ap
from . import decode_plan, measure


def _changed(left, right, a, b):
    # Compare masks on the same observed widths. An unchanged route is not
    # evidence of a treatment even when request timing happens to differ.
    for detail in (a, b):
        if detail is None:
            continue
        for w, n in detail["widths"].items():
            if n > detail["eager_widths"].get(w, 0) and (
                next((s for s in left if s >= w), None) != next((s for s in right if s >= w), None)
            ):
                return True
    return False


def summarize(out, jobs, session):
    from .ablation_report import compare, side

    out["corpus"] = session.get("corpus")
    out["order"] = ap.DECODE_ARMS
    out["pool"] = ap.DECODE_POOL
    calibration = jobs.get("A", {}).get("calibration", {})
    complete = (
        session.get("engine_loads") == 1
        and session.get("exit") == 0
        and session.get("release") == "PASS"
    )
    invalid = set()
    for arm in ap.DECODE_ARMS:
        job = jobs.get(arm, {})
        if not job.get("runtime") or not job.get("switch"):
            complete = False
            continue
        item = out["arms"][arm]
        sizes = decode_plan.mask(arm, calibration)
        allowed = job["switch"]["allowed"]
        if (
            allowed.get("pool") != list(ap.DECODE_POOL)
            or allowed.get("sizes") != sizes
            or job["runtime"]["sizes"] != sizes
            or allowed.get("graphs") != len(measure.STAGES) * len(ap.DECODE_POOL)
            or (arm == "C" and calibration.get("status") not in ("CALIBRATED", "UNCHANGED"))
        ):
            invalid.add(arm)
            complete = False
        cases = item["cases"] = {}
        for key in ap.cases("decode", arm):
            if key in job.get("skipped", {}):
                cases[key] = dict(status="NOT_RUN", reason=job["skipped"][key])
                continue
            data = job.get("cases", {}).get(key)
            if not data:
                cases[key] = dict(status="MISSING")
                complete = False
                continue
            result = side(job, key)
            result.pop("groups", None)
            stats = decode_plan.statistics(result.pop("counts"), sizes)
            if not stats or data["issues"]:
                complete = False
            result.update(
                decode=stats,
                issues=data["issues"],
                intervals=[w["intervals"] for w in data["waves"]],
            )
            cases[key] = result

    for left, right in combinations(ap.DECODE_ARMS, 2):
        if not all(jobs.get(k, {}).get("runtime") and jobs[k].get("switch") for k in (left, right)):
            continue
        pair = compare(jobs[left], jobs[right], session=session)
        for key, result in pair["cases"].items():
            if key in jobs[left].get("skipped", {}):
                result["status"] = "NOT_RUN"
                continue
            if result["status"] == "MISSING":
                continue
            result.pop("a")
            result.pop("b")
            a, b = (out["arms"][arm]["cases"][key]["decode"] for arm in (left, right))
            if invalid.intersection((left, right)):
                result["notes"].append("mask_unverified")
            if not a or not b:
                result["notes"].append("counter_gap")
            elif not _changed(jobs[left]["sizes"], jobs[right]["sizes"], a, b):
                result["notes"].append("unchanged_route")
            if result["notes"]:
                result["status"] = "DIAGNOSTIC"
        out["pairs"].append(pair)
    out["status"] = "COLLECTED" if complete else "REVIEW"
    return out
