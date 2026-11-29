"""Ouro W1 OFF/MISS/HIT paired timing and first-token-only Ascend profiling."""

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from benchmarks.ascend_prefix_benefit import WORKLOADS, workload_inputs
from benchmarks.ascend_varlen_prefill import batch_run
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroForCausalLM

W1 = WORKLOADS["W1"]
SEED = 797543261
ARMS = ("OFF", "MISS", "HIT")
PAIRS = (("MISS", "OFF"), ("HIT", "MISS"), ("HIT", "OFF"))
ROI = "w1.target_to_first_token"
POOL = (W1.residents + 1) * 4 * math.ceil((W1.length + W1.outputs - 1) / 16)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def fixtures(vocab, arm):
    warm_donor, warm_targets, _ = workload_inputs(W1, ~SEED, vocab)
    donor, (target,), _ = workload_inputs(W1, SEED, vocab)
    if arm == "MISS":
        forbidden = {target[0], warm_donor[0], warm_targets[0][0]}
        donor[0] = next(i for i in range(vocab) if i not in forbidden)
    return warm_donor, warm_targets, donor, target


def instrument(stack, obj, name, label):
    original = getattr(obj, name)

    def call(*args, **kwargs):
        with torch.profiler.record_function(label):
            return original(*args, **kwargs)

    stack.enter_context(patch.object(obj, name, call))


def target_run(engine, tokens, params, capture):
    cache = engine.cache_manager
    kernel = cache.attention.kernel
    paged = cache.attention.packed_pool_prefill
    rid = "target-0"
    engine.model_runner.synchronize()
    initial_hits = cache.prefix_hits
    steps = []
    first_id = None
    completed = None
    with ExitStack() as stack:
        if capture is not None:
            from torch_npu import profiler as p

            for obj, names in (
                (cache, ("lookup_prefix", "allocate", "publish_prefix")),
                (kernel, ("_plan", "_batched_prefill", "_forward")),
            ):
                for name in names:
                    instrument(stack, obj, name, "w1." + name)
            stack.enter_context(
                p.profile(
                    activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    experimental_config=p._ExperimentalConfig(
                        profiler_level=p.ProfilerLevel.Level1,
                        aic_metrics=p.AiCMetrics.PipeUtilization,
                        data_simplification=False,
                    ),
                    on_trace_ready=p.tensorboard_trace_handler(str(capture), analyse_flag=False),
                )
            )
        scope = torch.profiler.record_function(ROI) if capture is not None else nullcontext()
        with scope:
            start = perf_counter()
            engine.add_request(rid, tokens, params)
            while first_id is None:
                if not engine.has_unfinished_requests():
                    raise RuntimeError("target ended before first token")
                before_sdpa, before_fia = kernel.sdpa_calls, paged.calls
                outputs = engine.step()
                visible = perf_counter()
                for out in outputs:
                    if out.request_id == rid and out.token_ids:
                        first_id = out.token_ids[0]
                        ttft = (visible - start) * 1000
                        if out.finished:
                            completed = out
                schedule = engine.last_schedule
                if schedule is not None and schedule.phase.value == "prefill":
                    spans = [(r.token_start, r.token_count) for r in schedule.requests]
                    steps.append((spans, kernel.sdpa_calls - before_sdpa, paged.calls - before_fia))
    # Profiling has stopped. Preserve reservation, generation and teardown semantics.
    reserved = cache.allocated_blocks(rid)
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.request_id == rid and out.finished:
                completed = out
    engine.model_runner.synchronize()
    if (
        completed is None
        or completed.finish_reason != "length"
        or len(completed.token_ids) != W1.outputs
        or completed.exit_depths != [4] * W1.outputs
        or completed.token_ids[0] != first_id
        or cache.num_used_blocks
    ):
        raise RuntimeError("target length, depth, first token or drain mismatch")
    spans = [span for group, _, _ in steps for span in group]
    return dict(
        ttft_ms=ttft,
        first_token=first_id,
        generated_sha256=digest(completed.token_ids),
        output_tokens=len(completed.token_ids),
        hits=cache.prefix_hits - initial_hits,
        spans=spans,
        prefill_rows=sum(n for _, n in spans),
        prefill_sdpa=sum(s for _, s, _ in steps),
        prefill_fia=sum(f for _, _, f in steps),
        request_blocks_at_first_token=reserved,
    )


def run_arm(model, arm, capture):
    warm_donor, warm_targets, donor, target = fixtures(model.config.vocab_size, arm)
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(
            block_size=16, num_blocks=POOL, enable_prefix_caching=arm != "OFF"
        ),
        execution_config=ExecutionConfig(
            multi_stream=False, use_uva=False, packed_prefill=True, ascend_paged_prefill=True
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=256, max_num_batched_tokens=128
        ),
    )
    try:
        params = SamplingParams(
            temperature=0,
            min_loops=4,
            max_loops=4,
            max_tokens=128,
            ignore_eos=True,
            exit_threshold=1.0,
        )
        prime = replace(params, max_tokens=1)
        for prompts, sample, tag in (
            ([warm_donor], prime, "warm-donor"),
            (warm_targets, params, "warm"),
            ([donor], prime, "donor"),
        ):
            row = batch_run(engine, prompts, sample, tag=tag)
            if row["issues"] or (tag == "donor" and row["hit_tokens"]):
                raise RuntimeError(f"invalid {tag}: {row['issues']}, hits={row['hit_tokens']}")
        record = target_run(engine, target, params, capture)
        hits = 96 if arm == "HIT" else 0
        if (
            record["hits"] != hits
            or record["spans"] != [(hits, 128 - hits)]
            or record["request_blocks_at_first_token"] != 64
        ):
            raise RuntimeError(f"W1 input spans, hits or KV reservation mismatch: {record}")
        return dict(
            arm=arm,
            target_sha256=digest(target),
            donor_sha256=digest(donor),
            primer_s=row["wall_s"],
            **record,
        )
    finally:
        engine.close()


def paired(rows):
    rounds = defaultdict(dict)
    for row in rows:
        rounds[row["round"]][row["arm"]] = row
    result = []
    for a, b in PAIRS:
        vals = [group[a]["ttft_ms"] - group[b]["ttft_ms"] for group in rounds.values()]
        result.append(
            dict(
                pair=f"{a}-{b}",
                n=len(vals),
                median_ms=median(vals),
                min_ms=min(vals),
                max_ms=max(vals),
                by_round_ms=vals,
            )
        )
    return result


@torch.inference_mode()
def run(args):
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    if args.mode == "profile" and not shutil.which("msprof"):
        raise SystemExit("msprof missing; source the original CANN environment")
    args.output.mkdir(parents=True, exist_ok=False)
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    evidence = dict(
        status="RUNNING",
        mode=args.mode,
        seed=SEED,
        pool_blocks=POOL,
        checkpoint=str(args.checkpoint.resolve()),
        device=torch.npu.get_device_name(0),
        visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip(),
        runs=[],
    )
    path = args.output / "runs.json"
    save(path, evidence)
    orders = itertools.permutations(ARMS) if args.mode == "timing" else [ARMS]
    for rnd, order in enumerate(orders, 1):
        for arm in order:
            gc.collect()
            torch.npu.empty_cache()
            capture = args.output / arm if args.mode == "profile" else None
            if capture:
                capture.mkdir()
            row = run_arm(model, arm, capture)
            if capture and not any(p.is_dir() for p in capture.rglob("PROF_*")):
                raise RuntimeError(f"No CANN profile in {capture}; check torch_npu profiler logs")
            evidence["runs"].append(dict(round=rnd, **row))
            save(path, evidence)
            print(rnd, arm, f"{row['ttft_ms']:.2f} ms", flush=True)
    rows = evidence["runs"]
    if len({r["target_sha256"] for r in rows}) != 1:
        raise RuntimeError("target changed across arms")
    evidence.update(
        status="COMPLETE",
        paired=paired(rows),
        same_generated_outputs=len({r["generated_sha256"] for r in rows}) == 1,
    )
    save(path, evidence)


def family(name):
    if name.startswith("w1."):
        return "annotated host function"
    n = name.lower().replace("_", "")
    for label, patterns in (
        ("sync", ("synchronize", "eventsync", "streamwait", "waitforevent")),
        ("attention", ("attention", "flashattn", "sdpa")),
        (
            "gather/index",
            ("indexselect", "indexcopy", "scatter", "gather", "indexput", "aten::index"),
        ),
        (
            "mask/address candidates",
            ("aten::lt", "less", "arange", "triu", "clamp", "floordiv", "remainder"),
        ),
        ("matmul", ("matmul", "gemm", "batchmat", "aten::mm", "aten::bmm", "aten::linear")),
        ("copy/layout", ("memcpy", "memset", "copy", "contiguous", "clone", "transdata")),
    ):
        if any(s in n for s in patterns):
            return label
    return "other"


def trace_summary(path, arm):
    raw = json.loads(path.read_text())
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    devices = {
        str(e["pid"])
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and "ascend hardware" in str(e.get("args", {}).get("name", "")).lower()
    }
    windows = [e for e in events if e.get("ph") == "X" and e.get("name") == ROI]
    if len(windows) != 1:
        raise ValueError(f"{path}: expected one target window, got {len(windows)}")
    lo = float(windows[0]["ts"])
    hi = lo + float(windows[0]["dur"])
    host_pids = {str(windows[0]["pid"])} | {
        str(e["pid"])
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and "cann" in str(e.get("args", {}).get("name", "")).lower()
    }
    by_op = defaultdict(lambda: [0, 0.0])
    intervals = []
    for e in events:
        if e.get("ph") != "X" or e.get("name") == ROI:
            continue
        t = float(e["ts"])
        start = max(lo, t)
        end = min(hi, t + float(e["dur"]))
        if end <= start:
            continue
        name = str(e.get("name", "unknown"))
        cat = str(e.get("cat", "")).lower()
        device = str(e.get("pid")) in devices or cat in {"kernel", "memcpy", "memset"}
        if device:
            intervals.append((start, end))
        elif str(e.get("pid")) not in host_pids:
            continue
        side = "device" if device else "host"
        key = (side, family(name), name)
        by_op[key][0] += 1
        by_op[key][1] += (end - start) / 1000
    if not intervals:
        raise ValueError(f"{path}: no recorded NPU tasks in target window")
    cursor = lo
    gaps = []
    for start, end in sorted(intervals):
        if start > cursor:
            gaps.append(start - cursor)
        cursor = max(cursor, end)
    gaps.append(max(0, hi - cursor))
    return (
        [
            dict(arm=arm, side=s, family=f, op=n, count=c, total_ms=ms)
            for (s, f, n), (c, ms) in sorted(by_op.items())
        ],
        dict(
            window_ms=(hi - lo) / 1000,
            visible_task_union_ms=(hi - lo - sum(gaps)) / 1000,
            no_visible_task_ms=sum(gaps) / 1000,
            largest_gap_ms=max(gaps) / 1000,
        ),
    )


def summarize(args):
    root = args.output
    data = json.loads((root / "runs.json").read_text())
    timing = json.loads((args.timing / "runs.json").read_text())
    if (data["mode"], timing["mode"], data["status"], timing["status"]) != (
        "profile",
        "timing",
        "COMPLETE",
        "COMPLETE",
    ):
        raise ValueError("expected completed profile and timing runs")
    for key in ("seed", "sha", "checkpoint", "device", "visible", "torch", "torch_npu", "cann"):
        if timing[key] != data[key]:
            raise ValueError(f"timing and profile differ in {key}")
    ops = []
    windows = {}
    for r in data["runs"]:
        arm = r["arm"]
        candidates = [x for x in timing["runs"] if x["arm"] == arm]
        if any(
            x["target_sha256"] != r["target_sha256"] or x["donor_sha256"] != r["donor_sha256"]
            for x in candidates
        ):
            raise ValueError(f"{arm}: inputs differ between modes")
        folder = root / arm
        traces = list(folder.rglob("trace_view.json"))
        if not traces:
            from torch_npu import profiler

            profiler.analyse(str(folder.resolve()), max_process_number=1)
            traces = list(folder.rglob("trace_view.json"))
        if len(traces) != 1:
            raise RuntimeError(
                f"{folder}: expected one exported trace_view.json; check msprof export logs"
            )
        records, window = trace_summary(traces[0], arm)
        ops += records
        windows[arm] = dict(
            **window,
            trace=str(traces[0].relative_to(root)),
            profile_matches_all_timing_outputs=all(
                x["generated_sha256"] == r["generated_sha256"] for x in candidates
            ),
        )
    write_csv(root / "ops.csv", ops)
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for r in ops:
        x = groups[r["side"], r["family"]][r["arm"]]
        x[0] += r["count"]
        x[1] += r["total_ms"]
    diffs = []
    for (side, label), arms in sorted(groups.items()):
        row = dict(side=side, family=label)
        for arm in ARMS:
            row[arm + "_count"], row[arm + "_ms"] = arms[arm]
        for a, b in PAIRS:
            row[f"{a}-{b}_ms"] = arms[a][1] - arms[b][1]
        diffs.append(row)
    write_csv(root / "op_deltas.csv", diffs)
    save(
        root / "summary.json",
        dict(
            units="milliseconds; positive pair delta means slower",
            aggregation=(
                "Op durations are inclusive and may overlap. Device gaps use the union "
                "of observed intervals inside the target range."
            ),
            timing_pairs=timing["paired"],
            profile_pairs=data["paired"],
            timing_outputs_equal=timing["same_generated_outputs"],
            windows=windows,
            arms={
                a: dict(
                    ttft_ms_median=median(r["ttft_ms"] for r in timing["runs"] if r["arm"] == a),
                    **{
                        k: sorted({r[k] for r in timing["runs"] if r["arm"] == a})
                        for k in (
                            "hits",
                            "prefill_rows",
                            "prefill_sdpa",
                            "prefill_fia",
                            "request_blocks_at_first_token",
                        )
                    },
                )
                for a in ARMS
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "profile", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    if args.mode == "summarize":
        if not args.timing:
            parser.error("summarize needs --timing DIRECTORY")
        summarize(args)
    else:
        if not args.checkpoint or not args.checkpoint.is_dir():
            parser.error("supply a local --checkpoint directory")
        run(args)


if __name__ == "__main__":
    main()
