"""Untimed repeats for Prefill ACLGraph. Keep token choices and scores on the host."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from statistics import median

from . import ablation_plan as ap
from . import measure, pw_mix
from .arrivals import arrivals


def choice(token, scores):
    # Preserve a decision even when the engine does not return alternatives.
    top = []
    if isinstance(scores, dict):
        for key, item in scores.items():
            value = getattr(item, "logprob", None)
            if isinstance(value, (float, int)) and math.isfinite(value):
                top.append((value, int(key)))
    top.sort(reverse=True)
    gap = round(top[0][0] - top[1][0], 6) if len(top) > 1 else None
    return [int(token), gap, [key for _, key in top[:5]]]


class Choices:
    def __init__(self, engine):
        self.engine = engine
        self.rows = defaultdict(list)

    async def generate(self, *args, **kwargs):
        lane = int(kwargs["request_id"].rsplit("-", 1)[1])
        async for output in self.engine.generate(*args, **kwargs):
            result = output.outputs[0]
            scores = getattr(result, "logprobs", None) or ()
            for index, token in enumerate(result.token_ids):
                self.rows[lane].append(
                    choice(token, scores[index] if index < len(scores) else None)
                )
            yield output


def optional_failure(error):
    """Only an optional score or measurement failure may be skipped."""
    if isinstance(error, ExceptionGroup):
        return all(optional_failure(e) for e in error.exceptions)
    if isinstance(error, measure.CheckFailed):
        return error.__cause__ is None or optional_failure(error.__cause__)
    return isinstance(error, (TypeError, ValueError, NotImplementedError))


async def collect(engine, folder, job, prompts, info, mark, observe, delta):
    # Compare two calls per setting, independently of the number of timed waves.
    # The 16-prompt cohort isolates W2's target shape without a second W2 run.
    results = info["repeats"] = {}
    for key in ap.cases(job["topic"], job["arm"]):
        case = ap.CASES[key]
        if key == ap.W2 or key not in info["cases"]:
            continue
        if job["topic"] == "pw_mix":
            target = ap.pw_probe_arm(case)
            if target is None:
                continue
        elif job["topic"] in ap.SPLIT_TOPICS:
            if case not in ap.SPLIT_PROBES:
                continue
            target = ap.piecewise_key(case.width)
        elif key in ap.PROBE_TARGETS:
            target = ap.layout_key(ap.target_layout(key))
        else:
            continue
        incoming = ap.followers(case)
        mini = replace(case, cap=8 if incoming else 2)
        batch = ap.batch(case, prompts)
        before = await observe(engine, job, folder, "probe-" + key + "-before")
        runs = []
        for i in (1, 2):
            label = f"probe-{key}-{i}"
            mark(label)
            try:
                async with arrivals(engine, case) as (source, gate):
                    observer = Choices(source)
                    data = await measure.wave(
                        observer,
                        mini,
                        batch,
                        i,
                        prefix=job.get("request_prefix", "") + "probe-",
                        before_submit=gate,
                        logprobs=5,
                    )
                rows = [observer.rows[j] for j in range(case.requests)]
                if any(len(r) != mini.cap for r in rows):
                    raise measure.CheckFailed("incomplete_score_stream")
            except (measure.CheckFailed, TypeError, ValueError, NotImplementedError) as exc:
                if not optional_failure(exc):
                    raise
                info["warnings"].append(label + "_" + type(exc).__name__)
                measure.write(folder / (label + ".json"), {"error": str(exc)[:300]})
                break
            after = await observe(engine, job, folder, label + "-after")
            counts = delta(before, after)
            hits = None
            if counts is not None:
                if job["topic"] == "pw_mix":
                    hits = pw_mix.added(counts, target, case)
                else:
                    hits = [counts.get(f"{target}/{s}", 0) for s in measure.STAGES]
            before = after
            measure.write(folder / (label + ".json"), dict(data=data, rows=rows, counts=counts))
            runs.append(dict(rows=rows, hits=hits))
        if len(runs) == 2:
            results[key] = runs


def differences(left, right):
    """Compare only at the first split, while both sides have the same prefix."""
    # The offline report runs on the host, which may predate zip(strict=True).
    # Check lengths before breaking at the first split, even for unequal tokens.
    if len(left) != len(right):
        raise ValueError("different request counts")
    splits, gaps = [], []
    both = scored = 0
    for a, b in zip(left, right):
        if len(a) != len(b):
            raise ValueError("different probe lengths")
        for pos, (x, y) in enumerate(zip(a, b)):
            if x[0] == y[0]:
                continue
            splits.append(pos)
            if x[1] is not None and y[1] is not None:
                gaps.append(min(x[1], y[1]))
                scored += 1
                both += int(x[0] in y[2] and y[0] in x[2])
            break
    result = dict(n=len(left), changed=len(splits), first_token=splits.count(0))
    if splits:
        result.update(
            first_pos=min(splits),
            scored=scored,
            mutual_top5=both,
            smaller_gap_median=round(median(gaps), 6) if gaps else None,
        )
    return result


def compare(a, b, key):
    left = a.get("repeats", {}).get(key)
    right = b.get("repeats", {}).get(key)
    if not left or not right:
        return {"status": "MISSING"}
    aa, bb = ([r["rows"] for r in pair] for pair in (left, right))
    ax, bx = aa[0] + aa[1], bb[0] + bb[1]
    ab = differences(ax, bx)
    result = dict(
        aa=differences(*aa),
        bb=differences(*bb),
        ab=ab,
        hits_a=[r["hits"] for r in left],
        hits_b=[r["hits"] for r in right],
    )
    incoming = ap.followers(ap.CASES[key])
    # Async lookahead can schedule a delayed prompt alone at Prelude.
    start = 1 if incoming and a.get("topic") == "pw_mix" else 0
    if incoming:
        result["arrivals_ab"] = differences(
            aa[0][-incoming:] + aa[1][-incoming:], bb[0][-incoming:] + bb[1][-incoming:]
        )
    if not all(hits is not None and not any(hits) for hits in result["hits_a"]):
        status = "REFERENCE_UNCONFIRMED"
    elif not all(hits and all(hits[start:]) for hits in result["hits_b"]):
        status = "TARGET_UNCONFIRMED"
    elif result["aa"]["changed"] or result["bb"]["changed"]:
        status = "REPEAT_DRIFT"
    elif ab["changed"]:
        status = "CROSS_DRIFT"
    else:
        status = "OBSERVED_EQUAL"
    return dict(status=status, **result)
