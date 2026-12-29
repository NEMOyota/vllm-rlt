"""Run one engine session. Only explicitly compatible arms share the engine."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

from . import ablation_plan as ap
from . import decode_plan, measure, plan, prefill_probe, report
from .arrivals import arrivals
from .profile_run import ObservedEngine, cohorts


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class Sample(ObservedEngine):
    def __init__(self, engine, starters=None):
        super().__init__(engine)
        self.starters = starters
        self.ids = defaultdict(list)
        self.gaps = []
        self.arrival_ns = None
        self.spanning_gaps = []
        self.coalesced = 0

    async def generate(self, *args, **kwargs):
        lane = int(kwargs["request_id"].rsplit("-", 1)[1])
        old_stream = self.starters is None or lane < self.starters
        if not old_stream and self.arrival_ns is None:
            self.arrival_ns = time.perf_counter_ns()
        last = None
        async for output in super().generate(*args, **kwargs):
            tokens = output.outputs[0].token_ids
            if tokens:
                now = time.perf_counter_ns()
                if last is not None and old_stream:
                    self.gaps.append((now - last) / 1e6)
                    if self.arrival_ns is not None and last <= self.arrival_ns < now:
                        self.spanning_gaps.append(self.gaps[-1])
                if old_stream and len(tokens) > 1:
                    self.coalesced += 1
                last = now
                self.ids[lane].extend(tokens)
            yield output

    def intervals(self):
        # A multi-token DELTA lacks timestamps for its internal token gaps.
        # Keep client event statistics, never impute token timings from TPOT.
        result = dict(gaps=len(self.gaps), coalesced=self.coalesced)
        if self.starters is not None:
            result["across_arrival_ms"] = [round(g, 3) for g in self.spanning_gaps]
        if not self.gaps:
            return result
        metric = "event_gap_ms" if self.coalesced else "itl_ms"
        result[metric] = {
            f"p{p}": round(report.percentile(self.gaps, p / 100), 3) for p in (50, 95, 99)
        }
        result[metric].update(
            max=round(max(self.gaps), 3),
            over_500=sum(g > 500 for g in self.gaps),
            over_1000=sum(g > 1000 for g in self.gaps),
        )
        return result


async def observe(engine, job, folder, label):
    rows = await engine.collective_rpc("w_observe", args=(job["topic"], job["arm"] == "control"))
    measure.write(folder / (label + "-counts.json"), rows)
    if not isinstance(rows, (list, tuple)) or not all(isinstance(r, dict) for r in rows):
        return None
    if sorted(r.get("rank", -1) for r in rows) != list(range(8)):
        return None
    # Device free space is rank-local. Keep TP agreement strict for all counters.
    common = [{k: v for k, v in r.items() if k not in ("rank", "free_mib")} for r in rows]
    if not isinstance(common[0].get("counts"), dict) or any(r != common[0] for r in common):
        return None
    if job["topic"] in ap.PIECEWISE_TOPICS:
        free = [r.get("free_mib") for r in rows]
        if all(type(n) is int and n >= 0 for n in free):
            common[0]["min_free_mib"] = min(free)
    return common[0]


def delta(before, after):
    if not before or not after:
        return None
    first, last = before["counts"], after["counts"]
    result = {k: last.get(k, 0) - first.get(k, 0) for k in first.keys() | last.keys()}
    if any(v < 0 for v in result.values()):
        return None
    if "linked" in last:
        result["linked"] = last["linked"]
    return result


def dispatch(topic, arm, n, counts):
    if counts is None:
        return None
    if topic in ("batch", "prompt", "pure"):
        # Only the last allocated 128-token page may absorb a suffix.
        sizes = (
            (512, 1024) if topic == "batch" else (r[0] for r in ap.layouts(topic, arm) if r[1] == 1)
        )
        width = next((w for w in sizes if n <= w and (w - 1) // 128 == (n - 1) // 128), None)
        wanted = {}
        if arm in ("active", "single") and width:
            key = ap.layout_key((width, 1, 0))
            wanted = {f"{key}/{s}": 1 for s in measure.STAGES}
            wanted[f"{key}/live"] = n
            if n != width:
                wanted[f"{key}/padding"] = width - n
        return wanted == {k: v for k, v in counts.items() if v and k.startswith("prefill/")}
    expected = {}
    if topic == "short" and arm == "active" and n <= 256:
        expected["first"] = next(w for w in (64, 128, 256) if n <= w)
    if topic == "long" and arm != "control" and n >= 2048:
        expected["first"] = 2048
        if arm == "continuation" and n >= 4096:
            expected["suffix"] = 2048
    wanted = {
        f"{kind}/{width}/{stage}": 1 for kind, width in expected.items() for stage in measure.STAGES
    }
    actual = {k: v for k, v in counts.items() if v and k.startswith(("first/", "suffix/"))}
    return actual == wanted


async def run_wave(engine, case, batch, number, folder, label, *, prefix="", streams_only=False):
    async with arrivals(engine, case) as (source, before_submit):
        observer = Sample(source, case.requests - ap.followers(case) if streams_only else None)
        data = await measure.wave(
            observer, case, batch, number, prefix=prefix, before_submit=before_submit
        )
    outputs = [observer.ids[i] for i in range(len(data["requests"]))]
    data["outputs_hash"] = digest(outputs)
    data["first_hash"] = digest([row[:1] for row in outputs])
    data["intervals"] = observer.intervals()
    if streams_only:
        data["arrivals_ms"] = [
            round(row["ttft_ms"], 3) for row in data["requests"][-ap.followers(case) :]
        ]
    elif case in ap.OVERLAP:
        data["new_ttft_ms"] = round(data["requests"][-1]["ttft_ms"], 3)
    for i, row in enumerate(data["requests"]):
        row.update(observer.events.get(i, {}))
    measure.write(folder / (label + ".json"), data)
    return data


def legal(case, rows):
    return len(rows) == case.requests and all(
        0 < r["output"] <= case.limit(i)
        and (
            (r["finish"] == "length" and r["output"] == case.limit(i))
            or (not case.ignore_eos and r["finish"] == "stop")
        )
        for i, r in enumerate(rows)
    )


async def policy_snapshot(engine, folder):
    # Pause only between measurements. The scheduler flushes counters in EngineCore.
    await engine.pause_generation(mode="wait", clear_cache=False)
    try:
        return json.loads((folder / "policy.json").read_bytes())
    except (OSError, ValueError):
        return {}
    finally:
        await engine.resume_generation()


async def point(engine, folder, job, case, batch, mark):
    key = case.key
    prefix = job.get("request_prefix", "")
    mark(key + "-warmup")
    async with arrivals(engine, case) as (source, before_submit):
        await measure.wave(source, case, batch, 0, prefix=prefix, before_submit=before_submit)
    stream = job["topic"] == "stream"
    track_policy = stream or job["topic"] == "pw_budget"
    policy = await policy_snapshot(engine, folder) if track_policy else {}
    before = await observe(engine, job, folder, key + "-before")
    if job["topic"] == "routes" and key == ap.cases("routes", job["arm"])[0]:
        # The first controlled arrival is also an end-to-end probe before W2.
        warm = (before or {}).get("counts", {})
        print(
            "ROUTE_WARMUP",
            {
                s: sum(v for k, v in warm.items() if k.startswith(f"shape/{s}/"))
                for s in measure.STAGES
            },
            flush=True,
        )
    previous = before
    snapshots = []
    work = []
    outputs = []
    first = []
    issues = []
    timing = []
    for i in range(1, job["waves"] + 1):
        label = key + f"-wave{i}"
        mark(label)
        data = await run_wave(
            engine,
            case,
            batch,
            i,
            folder,
            label,
            prefix=prefix,
            streams_only=job["topic"] == "overlap"
            or (job["topic"] in (*ap.V5, "pw_mix") and bool(ap.followers(case))),
        )
        rows = data["requests"]
        if not legal(case, rows):
            issues.append(f"completion_{i}")
        work.append(digest([(r["output"], r["finish"]) for r in rows]))
        outputs.append(data["outputs_hash"])
        first.append(data["first_hash"])
        metrics = report.wave_metrics(data)
        if job["topic"] in ap.MEMORY_TOPICS or ap.TOPICS[job["topic"]].group == "v2":
            metrics["intervals"] = data["intervals"]
            if "arrivals_ms" in data:
                metrics["arrivals_ms"] = data["arrivals_ms"]
            if "new_ttft_ms" in data:
                metrics["new_ttft_ms"] = data["new_ttft_ms"]
        if job["topic"] in ap.WAVE_COUNTER_TOPICS:
            # Snapshot after the client clock stops. A single hit in three
            # waves is different from a reproducible three-wave result.
            after = await observe(engine, job, folder, label)
            change = delta(previous, after)
            if job["topic"] in ap.PIECEWISE_TOPICS:
                metrics["post_wave_free_mib"] = (after or {}).get("min_free_mib")
            if job["topic"] == "reuse":
                metrics["dispatch"] = change
            elif job["topic"] in ap.CAPACITY_TOPICS:
                # Keep per-wave treatment evidence separate from untimed probes.
                metrics["dispatch"] = (
                    {
                        k: n
                        for k, n in (change or {}).items()
                        if n and k.startswith(("prefill/", "shape/"))
                    }
                    if change is not None
                    else None
                )
            else:
                target = ap.layout_key(ap.TARGETS[key])
                metrics["target_hits"] = (
                    [change.get(f"{target}/{s}", 0) for s in measure.STAGES]
                    if change is not None
                    else None
                )
            previous = after
        snapshots.append(metrics)
        if job["topic"] in ("prompt", *ap.CAPACITY_TOPICS) and key == ap.W2:
            timing.append(cohorts(rows))
        if key in (ap.REFILL, ap.W4, ap.MIX.key):
            timing.append(cohorts(rows))
    after = (
        previous
        if job["topic"] in ap.WAVE_COUNTER_TOPICS
        else await observe(engine, job, folder, key + "-after")
    )
    counts = delta(before, after)
    end = await policy_snapshot(engine, folder) if track_policy else {}
    if stream and counts is not None:
        for name in ("fused_steps", "budget_hits"):
            if name in end and name in policy and end[name] >= policy[name]:
                counts[name] = end[name] - policy[name]
            else:
                issues.append("missing_" + name)
    if counts is None:
        issues.append("counter_gap")
    elif min(counts.get("decode/" + s, 0) for s in measure.STAGES) <= 0:
        issues.append("decode_not_seen")
    summary = report.aggregate(snapshots, job["waves"])
    if job["topic"] == "pw_budget":
        summary["scheduler"] = [policy, end]
    if job["topic"] in ap.DETAILED:
        summary.update(
            requests=case.requests * job["waves"],
            input_tokens=sum(map(len, batch)) * job["waves"],
        )
        if counts is not None and (
            counts.get("route_gap")
            or not any(v for k, v in counts.items() if k.startswith("shape/"))
        ):
            issues.append("route_gap")
    return dict(
        **summary,
        inputs=digest([case.key, case.lengths or case.cap, case.ignore_eos, batch]),
        work=work,
        outputs=outputs,
        first=first,
        issues=issues,
        counts=counts,
        groups=timing,
    )


async def boundary(engine, folder, job, prompts, i, n):
    label = f"boundary-{i}-{n}"
    case = plan.Case(label, n, 2, 1, 1)
    before = await observe(engine, job, folder, label + "-before")
    prompt = (prompts[4096][0] + prompts[4096][1])[:n]
    data = await run_wave(
        engine, case, [prompt], 1, folder, label, prefix=job.get("request_prefix", "")
    )
    after = await observe(engine, job, folder, label + "-after")
    counts = delta(before, after)
    return dict(
        n=n,
        outputs=data["outputs_hash"],
        ttft_ms=data["requests"][0]["ttft_ms"],
        dispatch=dispatch(job["topic"], job["arm"], n, counts),
        counts=counts,
        complete=legal(case, data["requests"]),
    )


async def calibrate(engine, folder, job, prompts):
    from vllm_rlt.worker.decode_buckets import plan_decode_buckets

    # Last 64 ShareGPT rows train the bucket plan. Only the first 64 enter W7.
    case = ap.CASES[ap.W7]
    holdout = prompts[None][-case.requests :]
    before = await observe(engine, job, folder, "calibration-before")
    await run_wave(engine, case, holdout, 7, folder, "calibration")
    after = await observe(engine, job, folder, "calibration-after")
    if not before or not after:
        return None
    counts = {int(k): v - before["widths"].get(k, 0) for k, v in after["widths"].items()}
    if not sum(counts.values()) or any(n < 0 for n in counts.values()):
        return None
    return plan_decode_buckets(plan.SIZES, counts)


async def calibrate_decode(engine, folder, job, prompts):
    """A disjoint training cohort. Neither warmup nor benchmark waves train C."""
    case = ap.DECODE_CAL
    batch = prompts["calibration"]
    before = await observe(engine, job, folder, "train-before")
    data = await run_wave(engine, case, batch, 1, folder, "train", prefix=job["request_prefix"])
    after = await observe(engine, job, folder, "train-after")
    stats = decode_plan.statistics(delta(before, after), plan.SIZES)
    if not stats or not legal(case, data["requests"]) or not sum(stats["stage_replays"]):
        return {"status": "MISSING"}
    # Eager widths may not be eligible for shared TP padding.
    widths = {k: n - stats["eager_widths"].get(k, 0) for k, n in stats["widths"].items()}
    return dict(
        decode_plan.calibrate({k: n for k, n in widths.items() if n}),
        inputs=digest([case.lengths, batch]),
        eager=stats["eager"],
    )


def recoverable(error):
    # Phase 3 wraps TaskGroup errors in CheckFailed. Preserve engine failures.
    cause = error.__cause__
    return not cause or (
        isinstance(cause, ExceptionGroup)
        and all(isinstance(e, measure.CheckFailed) for e in cause.exceptions)
    )


async def suite(engine, folder, job, prompts, info, mark):
    topic, arm = job["topic"], job["arm"]
    options = {"utilization": ap.V2_GRAPH_UTILIZATION} if topic in ap.V2_GRAPH_TOPICS else {}
    runtime, peaks = await measure.inventory(engine, "rlt_tp8", folder, "initial", **options)
    info["runtime"] = {
        k: v
        for k, v in runtime.items()
        if k not in ("rank", "peak_mib", "backend_evidence", "replays")
    }
    info["peaks"] = peaks
    if topic in ("fcfs", "stream"):
        try:
            info["policy"] = json.loads((folder / "policy.json").read_bytes())
        except (OSError, ValueError):
            info["warnings"].append("policy_missing")
    initial = await observe(engine, job, folder, "initial")
    if topic in ap.ROUTE_TOPICS:
        info["policy"] = (initial or {}).get("policy")
    if topic in ap.DETAILED:
        info["layouts"] = (initial or {}).get("layouts", [])
        wanted = ap.phase3_layouts() if topic == "routes" else ap.layouts(topic, arm)
        expected = [list(r[:3]) + [r[3] if len(r) > 3 else None] for r in wanted]
        if info["layouts"] != expected:
            info["warnings"].append("inventory_gap")
        if info["policy"] != {"policy": "fcfs", "prefer_running_core": True}:
            info["warnings"].append("policy_gap")
    if topic == "moe":
        info["overlap"] = (initial or {}).get("overlap")
    if topic == "decode" and arm == "A":
        mark("calibration")
        try:
            info["calibration"] = await calibrate_decode(engine, folder, job, prompts)
        except measure.CheckFailed as exc:
            if not recoverable(exc):
                raise
            info["calibration"] = {"status": "MISSING"}
        if info["calibration"]["status"] == "MISSING":
            info["warnings"].append("missing_calibration")
    if topic == "buckets" and arm == "control":
        mark("calibration")
        try:
            info["calibration"] = await calibrate(engine, folder, job, prompts)
        except measure.CheckFailed as e:
            if not recoverable(e):
                raise
            info["calibration"] = None
        if not info["calibration"]:
            info["warnings"].append("missing_calibration")
    for i, n in enumerate(ap.bounds(topic, arm)):
        mark(f"boundary-{i}-{n}")
        try:
            result = await boundary(engine, folder, job, prompts, i, n)
            if not result["complete"] or not result["dispatch"]:
                info["warnings"].append(f"boundary_{i}")
            info["boundaries"].append(result)
        except measure.CheckFailed as e:
            if not recoverable(e):
                raise
            info["warnings"].append(f"boundary_{i}")
            info["boundaries"].append(dict(n=n, complete=False))
    for key in ap.cases(topic, arm):
        if topic == "decode" and key == ap.W7 and info["corpus"]["source"] == "synthetic_fixed":
            info["skipped"] = {key: "no_local_sharegpt"}
            continue
        case = ap.CASES[key]
        try:
            result = await point(engine, folder, job, case, ap.batch(case, prompts), mark)
            if result["issues"]:
                info["warnings"].append(key)
            info["cases"][key] = result
        except measure.CheckFailed as e:
            if not recoverable(e):
                raise
            info["warnings"].append(key + "_incomplete")
        mark(key + "-done")
    if topic in (*ap.V3, *ap.CAPACITY_TOPICS):
        await prefill_probe.collect(engine, folder, job, prompts, info, mark, observe, delta)
    if topic == "reuse":
        await repeat_decode(engine, folder, job, prompts, info, mark)
    try:
        _, info["peaks"] = await measure.inventory(engine, "rlt_tp8", folder, "end", **options)
    except measure.CheckFailed:
        info["warnings"].append("final_inventory")


async def repeat_decode(engine, folder, job, prompts, info, mark):
    """Two untimed batches per arm distinguish local drift from cross-arm differences."""
    case = plan.Case("Repeat", 128, 8, 3, 3)
    info["repeat"] = []
    for i in (1, 2):
        mark(f"repeat-{i}")
        observer = prefill_probe.Choices(engine)
        try:
            data = await measure.wave(
                observer,
                case,
                prompts[case.width][: case.requests],
                i,
                prefix=job["request_prefix"],
            )
            rows = [observer.rows[j] for j in range(case.requests)]
            if not legal(case, data["requests"]) or any(len(r) != case.cap for r in rows):
                raise measure.CheckFailed("incomplete_repeat")
        except measure.CheckFailed as exc:
            if not recoverable(exc):
                raise
            info["warnings"].append("repeat_missing")
            break
        measure.write(folder / f"repeat-{i}.json", dict(rows=rows, data=data))
        info["repeat"].append(rows)


async def begin_arm(engine, root, folder, job):
    """Wait for the async batch queue and devices, then change dispatch on all ranks."""
    topic, arm = job["topic"], job["arm"]
    # Prefix caching is disabled. Preserve the KV allocation and static graph bindings.
    await engine.pause_generation(mode="wait", clear_cache=False)
    if topic in ("fcfs", "stream", "pw_budget"):
        measure.write(root / "next_policy.json", {"arm": arm})
    args = (topic, arm, job["sizes"]) if topic == "decode" else (topic, arm)
    rows = await engine.collective_rpc("w_begin_arm", args=args)
    measure.write(folder / "switch.json", rows)
    rows = sorted(rows, key=lambda r: r["rank"])
    if [r["rank"] for r in rows] != list(range(8)) or any(
        r["arm"] != arm or r["allowed"] != rows[0]["allowed"] for r in rows
    ):
        # Never enter collective replay with a partial or inconsistent mask.
        raise RuntimeError("inconsistent_tp_switch")
    if topic == "decode" and rows[0]["allowed"].get("sizes") != job["sizes"]:
        raise RuntimeError("wrong_decode_mask")
    await engine.resume_generation()
    return dict(
        workers=[r["pid"] for r in rows],
        **({"probes": [r.get("probe") for r in rows]} if topic == "reuse" else {}),
        allowed=rows[0]["allowed"],
        residual_states=sum(r["residual_states"] for r in rows),
        peak_reset=all(r["peak_reset"] for r in rows),
    )


async def resident_suite(engine, folder, job, prompts, info, mark):
    topic = job["topic"]
    results = info["results"] = {}
    for arm in ap.TOPICS[topic].arms:
        dest = folder / arm
        dest.mkdir()
        spec = dict(job, arm=arm, request_prefix=f"{topic}-{arm}-")
        if topic == "decode":
            calibration = results.get("A", {}).get("calibration", {})
            spec["sizes"] = decode_plan.mask(arm, calibration)
            print("DECODE_MASK", arm, spec["sizes"], flush=True)
        row = results[arm] = dict(
            **spec, corpus=info["corpus"], warnings=[], cases={}, boundaries=[], status="RUNNING"
        )

        def checkpoint(phase):
            row["phase"] = phase
            mark(f"{arm}/{phase}")

        started = time.monotonic()
        try:
            checkpoint("switch")
            row["switch"] = await begin_arm(engine, folder, dest, spec)
            if row["switch"]["residual_states"]:
                row["warnings"].append("residual_states")
            checkpoint("inventory")
            await suite(engine, dest, spec, prompts, row, checkpoint)
            row["status"] = "REVIEW" if row["warnings"] else "COLLECTED"
            if row["warnings"]:
                info["warnings"].append(arm)
            checkpoint("done")
        except measure.Stopped:
            row["status"] = "STOPPED"
            raise
        except Exception:
            row["status"] = "FAIL"
            raise
        finally:
            row["elapsed_s"] = round(time.monotonic() - started, 2)
            measure.write(dest / "result.json", row)


def prepare_prompts(tokenizer, path, topic):
    # Only fixed shapes are allowed to use a deterministic local substitute.
    # A present corpus must always pass its original digest check.
    if topic in ("reuse", "pw_profile", "decode") and not path.exists():
        rows = [
            {
                "conversations": [
                    {
                        "from": "human",
                        "value": f"Request {i}. Explain latency for {i + 1} concurrent requests.",
                    }
                ]
            }
            for i in range(plan.CORPUS_SIZE)
        ]
        cases = [ap.CASES[key] for key in ap.TOPICS[topic].cases if key != ap.W7]
        assert all(case.width is not None for case in cases)
        prompts, corpus = measure.prepare(
            tokenizer, rows, plan.REQUIRED if topic == "pw_profile" else cases
        )
        corpus["source"] = "synthetic_fixed"
    else:
        data = measure.read_sharegpt(path, plan.DIGEST)
        cases = (
            [ap.CASES[k] for k in ap.TOPICS[topic].cases] if topic == "decode" else plan.REQUIRED
        )
        prompts, corpus = measure.prepare(tokenizer, data, cases)
        if topic in ("reuse", "pw_profile", "decode"):
            corpus["source"] = "sharegpt_fixed"
    if topic == "decode":
        prompts["calibration"] = []
        for i in range(ap.DECODE_CAL.requests):
            raw = tokenizer.encode(f"Calibration {i}. Describe a tree.", add_special_tokens=False)
            ids = measure.token_ids(raw)
            width = ap.DECODE_CAL.width
            prompts["calibration"].append((ids * (width // len(ids) + 1))[:width])
    return prompts, corpus


async def run(folder, job, info, mark):
    mark("plugins")
    measure.check_plugin("rlt_tp8")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.tokenizers import get_tokenizer
    from vllm.v1.engine.async_llm import AsyncLLM

    os.chdir(folder)
    mark("tokenize")
    model = os.environ["MODEL_DIR"]
    prompts, info["corpus"] = prepare_prompts(
        get_tokenizer(model, local_files_only=True),
        Path(os.environ["RLT_SHAREGPT_PATH"]),
        job["topic"],
    )
    options = ap.engine_options(job["topic"], job["arm"], job.get("sizes"))
    measure.write(folder / "options.json", options)
    mark("load")
    started = time.monotonic()
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, **options))
    try:
        info.update(engine_loads=1, load_s=round(time.monotonic() - started, 2))
        run_suite = resident_suite if job["arm"] == "resident" else suite
        await run_suite(engine, folder, job, prompts, info, mark)
        if job["topic"] == "pw_profile":
            from .v71_run import profile_suite

            # Freeze both timed arms before any tracing. The host excludes
            # subsequent samples from benchmark HBM and reads profile progress separately.
            measure.write(folder / "benchmark.json", info)
            await profile_suite(engine, folder, job, prompts)
    finally:
        engine.shutdown()


def main():
    folder = Path(os.environ["W_RUN"])
    job = json.loads((folder / "job.json").read_bytes())
    info = dict(**job, status="RUNNING", warnings=[], cases={}, boundaries=[])

    def mark(phase):
        info["phase"] = phase
        measure.write(folder / "progress.json", info)
        print("PHASE", phase, flush=True)
        if (folder.parents[3] / "STOP").exists():
            raise measure.Stopped()

    try:
        asyncio.run(run(folder, job, info, mark))
    except measure.Stopped:
        info["status"] = "STOPPED"
        return 3
    except Exception as e:
        info.update(status="FAIL", error_type=type(e).__name__)
        traceback.print_exc()
        return 1
    else:
        info.update(phase="done", status="COLLECTED" if not info["warnings"] else "REVIEW")
        return 0
    finally:
        measure.write(folder / "progress.json", info)


if __name__ == "__main__":
    raise SystemExit(main())
