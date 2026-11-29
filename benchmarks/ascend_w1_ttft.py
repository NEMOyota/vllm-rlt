"""Profile exactly three W1 first-token windows on one Ascend 910B3 (OFF, MISS, HIT)."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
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
    from torch_npu import profiler as p

    cache = engine.cache_manager
    kernel = cache.attention.kernel
    paged = cache.attention.packed_pool_prefill
    rid = "target-0"
    engine.model_runner.synchronize()
    initial_hits = cache.prefix_hits
    steps = []
    first_id = None

    with ExitStack() as stack:
        for obj, names in (
            (cache, ("lookup_prefix", "allocate", "publish_prefix")),
            (kernel, ("_plan", "_batched_prefill", "_forward")),
        ):
            for name in names:
                instrument(stack, obj, name, "w1." + name)
        stack.enter_context(
            p.profile(
                activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                record_shapes=True,
                profile_memory=False,
                with_stack=False,
                experimental_config=p._ExperimentalConfig(
                    profiler_level=p.ProfilerLevel.Level1, data_simplification=False
                ),
                on_trace_ready=p.tensorboard_trace_handler(str(capture), analyse_flag=False),
            )
        )
        with torch.profiler.record_function(ROI):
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
                schedule = engine.last_schedule
                if schedule is not None and schedule.phase.value == "prefill":
                    spans = [(r.token_start, r.token_count) for r in schedule.requests]
                    steps.append((spans, kernel.sdpa_calls - before_sdpa, paged.calls - before_fia))
    # Sample the full reservation before releasing the request. No decode step follows.
    reserved = cache.allocated_blocks(rid)
    finished = engine.abort_request(rid)
    engine.model_runner.synchronize()
    if (
        finished.finish_reason != "abort"
        or finished.token_ids != [first_id]
        or finished.exit_depths != [4]
        or cache.num_used_blocks
        or engine.has_unfinished_requests()
    ):
        raise RuntimeError("unexpected first-token result or incomplete release")
    spans = [span for group, _, _ in steps for span in group]
    return dict(
        ttft_ms=ttft,
        first_token=first_id,
        output_budget=params.max_tokens,
        observed_output_tokens=len(finished.token_ids),
        exit_depth=finished.exit_depths[0],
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


@torch.inference_mode()
def run(args):
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    if not shutil.which("msprof"):
        raise SystemExit("msprof missing; source the original CANN environment")
    args.output.mkdir(parents=True, exist_ok=False)
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    chip = torch.npu.get_device_name(0)
    if "910B3" not in chip.upper().replace(" ", ""):
        raise SystemExit(f"This W1 experiment requires a 910B3; selected device reports {chip!r}")
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    evidence = dict(
        status="RUNNING",
        experiment="w1-first-token-profile",
        seed=SEED,
        pool_blocks=POOL,
        config=dict(
            input_tokens=W1.length,
            shared_prefix=W1.prefix,
            output_budget=W1.outputs,
            concurrency=W1.clients,
            block_size=16,
            loops=4,
            dtype="bfloat16",
            allow_hf32=bool(torch.npu.matmul.allow_hf32),
        ),
        checkpoint=str(args.checkpoint.resolve()),
        device=chip,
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
    for arm in ARMS:
        gc.collect()
        torch.npu.empty_cache()
        capture = args.output / arm
        capture.mkdir()
        row = run_arm(model, arm, capture)
        if not any(p.is_dir() for p in capture.rglob("PROF_*")):
            raise RuntimeError(f"No CANN profile in {capture}; check torch_npu profiler logs")
        evidence["runs"].append(row)
        save(path, evidence)
        print(arm, f"profiled TTFT {row['ttft_ms']:.2f} ms", flush=True)
    if len({r["target_sha256"] for r in evidence["runs"]}) != 1:
        raise RuntimeError("target changed across arms")
    evidence["status"] = "COMPLETE"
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
    host_pid = str(windows[0]["pid"])
    api_names = ("cann", "ascendcl", "runtime", "node@launch", "model@")
    cann_pids = {
        str(e.get("pid"))
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and any(key in str(e.get("args", {}).get("name", "")).lower() for key in api_names)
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
            side = "device"
        elif (
            str(e.get("pid")) in cann_pids
            or any(k in cat for k in api_names)
            or name.lower().startswith(("acl", "rtstream", "rtevent", "rtmemcpy", "rtkernel"))
        ):
            side = "CANN API"
        elif str(e.get("pid")) == host_pid:
            side = "host"
        else:
            continue
        args = e.get("args", {})
        shape = next(
            (
                v
                for k, v in args.items()
                if k.lower().replace("_", " ") in {"input shapes", "input shape", "input dims"}
                and v
            ),
            None,
        )
        shape = "" if shape is None else (shape if isinstance(shape, str) else json.dumps(shape))
        key = (side, family(name), name, shape)
        by_op[key][0] += 1
        by_op[key][1] += (end - start) / 1000
    if not intervals:
        raise ValueError(f"{path}: no recorded NPU tasks in target window")
    cursor = lo
    gaps = []
    for start, end in sorted(intervals):
        if start > cursor:
            gaps.append((cursor - lo, start - cursor))
        cursor = max(cursor, end)
    if cursor < hi:
        gaps.append((cursor - lo, hi - cursor))
    gap_us = sum(duration for _, duration in gaps)
    return (
        [
            dict(arm=arm, side=s, family=f, op=n, input_shape=shape, count=c, total_ms=ms)
            for (s, f, n, shape), (c, ms) in sorted(by_op.items())
        ],
        dict(
            window_ms=(hi - lo) / 1000,
            visible_task_union_ms=(hi - lo - gap_us) / 1000,
            no_visible_task_ms=gap_us / 1000,
            longest_gaps_ms=[
                dict(start_ms=start / 1000, duration_ms=duration / 1000)
                for start, duration in sorted(gaps, key=lambda g: -g[1])[:3]
            ],
            cann_api_events=sum(
                count for (side, _, _, _), (count, _) in by_op.items() if side == "CANN API"
            ),
            shaped_events=sum(count for (_, _, _, shape), (count, _) in by_op.items() if shape),
        ),
    )


def summarize(root):
    data = json.loads((root / "runs.json").read_text())
    if (
        data.get("experiment") != "w1-first-token-profile"
        or data["status"] != "COMPLETE"
        or [r["arm"] for r in data["runs"]] != list(ARMS)
    ):
        raise ValueError("expected one completed OFF, MISS and HIT capture")
    ops = []
    for r in data["runs"]:
        arm = r["arm"]
        folder = root / arm
        traces = list(folder.rglob("trace_view.json"))
        if not traces:
            from torch_npu.profiler.profiler import analyse

            analyse(str(folder.resolve()), max_process_number=1)
            traces = list(folder.rglob("trace_view.json"))
        if len(traces) != 1:
            raise RuntimeError(
                f"{folder}: expected one exported trace_view.json; check msprof export logs"
            )
        records, window = trace_summary(traces[0], arm)
        ops += records
        r["window"] = dict(**window, trace=str(traces[0].relative_to(root)))
    write_csv(root / "ops.csv", ops)
    ttft = {r["arm"]: r["ttft_ms"] for r in data["runs"]}
    data["profiled_ttft_delta_ms"] = {f"{a}-{b}": ttft[a] - ttft[b] for a, b in PAIRS}
    save(root / "summary.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for the three profiles"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--export-only", action="store_true", help="retry offline export of existing profiles"
    )
    args = parser.parse_args()
    if not args.export_only:
        if not args.checkpoint or not args.checkpoint.is_dir():
            parser.error("supply a local --checkpoint directory")
        run(args)
    summarize(args.output)


if __name__ == "__main__":
    main()
