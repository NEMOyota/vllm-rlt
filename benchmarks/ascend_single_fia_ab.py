"""Whole-model, same-card A/B for single prefix-hit suffixes (W1 and W3)."""

import argparse
import csv
import gc
import json
import math
import os
import re
import subprocess
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from benchmarks import ascend_w1_ttft as w1
from benchmarks.ascend_prefix_benefit import WORKLOADS, workload_inputs
from benchmarks.ascend_single_fia import timed_events
from benchmarks.ascend_varlen_prefill import batch_run
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.kernels.ascend_attention import AscendPagedPrefill
from vllm_rlt.models import OuroForCausalLM

CHUNK = 256
STATES = ("HIT", "OFF", "MISS")
READ = "p003.attention_read"


class LegacySingleGuard(AscendPagedPrefill):
    """Replay deb103d's first rejection on the same checkout, only in benchmark A."""

    def __call__(self, q, keys, values, layer, batch):
        if not batch.packed_ranges or len(batch.packed_ranges) < 2:
            return None
        return super().__call__(q, keys, values, layer, batch)


def run_arm(model, work, seed, arm, state, capture=None):
    blocks = 2 * 4 * math.ceil((work.length + work.outputs - 1) / 16)
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(
            block_size=16, num_blocks=blocks, enable_prefix_caching=state != "OFF"
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=CHUNK, max_num_batched_tokens=min(CHUNK, work.length)
        ),
        execution_config=ExecutionConfig(
            packed_prefill=True, ascend_paged_prefill=True, multi_stream=False, use_uva=False
        ),
    )
    try:
        cache = engine.cache_manager
        original = cache.attention.packed_pool_prefill
        if original is None:
            raise RuntimeError("Ascend paged prefill unavailable on this backend")
        if arm == "A":
            cache.attention.packed_pool_prefill = LegacySingleGuard(original.fused_attention)
        params = SamplingParams(
            temperature=0,
            min_loops=4,
            max_loops=4,
            max_tokens=work.outputs,
            exit_threshold=1.0,
            ignore_eos=True,
        )
        warm, warm_targets, _ = workload_inputs(work, ~seed, model.config.vocab_size)
        donor, targets, _ = workload_inputs(work, seed, model.config.vocab_size)
        if state == "MISS":
            excluded = {targets[0][0], warm[0], warm_targets[0][0]}
            donor[0] = next(t for t in range(model.config.vocab_size) if t not in excluded)
        for prompts, sample, tag in (
            ([warm], replace(params, max_tokens=1), "warm-donor"),
            (warm_targets, params, "warm"),
            ([donor], replace(params, max_tokens=1), "primer"),
        ):
            setup = batch_run(engine, prompts, sample, tag=tag)
            if setup["issues"] or (tag == "primer" and setup["hit_tokens"]):
                raise RuntimeError(f"invalid {tag}: hits={setup['hit_tokens']} {setup['issues']}")

        hits = work.prefix if state == "HIT" else 0
        spans = [(s, min(CHUNK, work.length - s)) for s in range(hits, work.length, CHUNK)]
        per_chunk = cache.num_layers * cache.storage_depths
        expected_fia = sum(
            per_chunk for s, n in spans if arm == "B" and hits and s >= hits and n > 1
        )
        expected_sdpa = len(spans) * per_chunk - expected_fia
        info = dict(
            target_sha256=w1.digest(targets[0]),
            donor_sha256=w1.digest(donor),
            arm=arm,
            state=state,
            pool_blocks=blocks,
        )
        if capture is not None:
            # target_run scopes the profiler to submit -> first token, then aborts.
            with ExitStack() as stack:
                w1.instrument(stack, cache, "_attend_prepared", READ)
                row = w1.target_run(engine, targets[0], params, capture)
            if (
                row["hits"] != hits
                or row["spans"] != spans
                or row["prefill_fia"] != expected_fia
                or row["prefill_sdpa"] != expected_sdpa
                or row["request_blocks_at_first_token"] != blocks // 2
            ):
                raise RuntimeError(f"unexpected profiled route: {row}")
            return dict(**info, **row)

        kernel = cache.attention.kernel
        before = kernel.sdpa_calls
        row = batch_run(engine, targets, params, tag="target")
        actual_spans = [(s, n) for batch in row["prefill_batches"] for _, s, n in batch]
        decode_sdpa = kernel.sdpa_calls - before - row["prefill_sdpa_calls"]
        if (
            row["hits"] != [hits]
            or row["hit_tokens"] != hits
            or actual_spans != spans
            or row["fia_calls"] != expected_fia
            or row["prefill_sdpa_calls"] != expected_sdpa
            or (params.max_tokens > 1 and decode_sdpa <= 0)
        ):
            row["issues"].append(
                f"expected hits={hits}, spans={spans}, "
                f"SDPA/FIA={expected_sdpa}/{expected_fia}, decode SDPA>0"
            )
        return dict(
            **info,
            **row,
            prefill_rows=sum(n for _, n in actual_spans),
            decode_sdpa_calls=decode_sdpa,
            output_sha256=w1.digest(row["tokens"][0]),
        )
    finally:
        engine.close()


def first_diff(a, b):
    for pos, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return dict(position=pos, a=x, b=y)
    if len(a) != len(b):
        return dict(position=min(len(a), len(b)) + 1, lengths=[len(a), len(b)])
    return None


def plan(cases, rounds):
    for i in range(rounds):
        for case in cases:
            for j, state in enumerate(STATES):
                if state != "HIT" and i >= 2:
                    continue
                yield case, i + 1, state, ("A", "B") if (i + j) % 2 == 0 else ("B", "A")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(args, model):
    runs, pairs, summaries = [], [], []
    previous = {}
    for case, round_no, state, order in plan(args.cases, args.rounds):
        pair = {}
        for arm in order:
            gc.collect()
            torch.npu.empty_cache()
            row = run_arm(model, WORKLOADS[case], args.seed, arm, state)
            row.update(case=case, round=round_no)
            old = previous.setdefault((case, state, arm), row["tokens"][0])
            row["repeat_difference"] = first_diff(old, row["tokens"][0])
            pair[arm] = row
            runs.append(row)
            w1.save(args.out / "runs.json", runs)
        a, b = pair["A"], pair["B"]
        diff = first_diff(a["tokens"][0], b["tokens"][0])
        valid = (
            not a["issues"]
            and not b["issues"]
            and a["target_sha256"] == b["target_sha256"]
            and a["donor_sha256"] == b["donor_sha256"]
            and diff is None
            and a["repeat_difference"] is None
            and b["repeat_difference"] is None
            and a["decode_sdpa_calls"] == b["decode_sdpa_calls"]
        )
        ms_a, ms_b = a["ttft_p50_ms"], b["ttft_p50_ms"]
        pairs.append(
            dict(
                case=case,
                round=round_no,
                state=state,
                order="".join(order),
                status="PASS" if valid else "DIAGNOSTIC",
                first_diff=json.dumps(diff),
                A_ms=ms_a,
                B_ms=ms_b,
                saved_ms=ms_a - ms_b,
                ttft_reduction_pct=100 * (ms_a - ms_b) / ms_a,
            )
        )
        write_csv(args.out / "pairs.csv", pairs)
        print(case, round_no, state, pairs[-1]["status"], f"A-B {ms_a - ms_b:+.2f} ms", flush=True)
    for case in args.cases:
        for state in STATES:
            rows = [p for p in pairs if p["case"] == case and p["state"] == state]
            values = [r["saved_ms"] for r in rows]
            summaries.append(
                dict(
                    case=case,
                    state=state,
                    rounds=len(rows),
                    status="PASS" if all(r["status"] == "PASS" for r in rows) else "DIAGNOSTIC",
                    median_saved_ms=median(values),
                    min_saved_ms=min(values),
                    max_saved_ms=max(values),
                    faster_rounds=sum(v > 0 for v in values),
                    median_reduction_pct=median(r["ttft_reduction_pct"] for r in rows),
                )
            )
    # Separate a historical BF16 cache-on/off difference from changing HIT's implementation.
    cold = []
    for row in runs:
        if row["state"] != "OFF":
            base = next(
                r
                for r in runs
                if (r["case"], r["arm"], r["state"]) == (row["case"], row["arm"], "OFF")
                and r["round"] == min(row["round"], 2)
            )
            if row["target_sha256"] != base["target_sha256"]:
                raise RuntimeError("different targets across cache arms")
            cold.append(
                dict(
                    case=row["case"],
                    state=row["state"],
                    arm=row["arm"],
                    round=row["round"],
                    off_round=base["round"],
                    difference=first_diff(base["tokens"][0], row["tokens"][0]),
                )
            )
    status = "PASS" if all(s["status"] == "PASS" for s in summaries) else "DIAGNOSTIC"
    write_csv(args.out / "summary.csv", summaries)
    w1.save(
        args.out / "summary.json",
        dict(
            ab_status=status,
            summary=summaries,
            cache_vs_off=cold,
            cache_output_status="DIFFERENCE" if any(r["difference"] for r in cold) else "PASS",
        ),
    )
    return status == "PASS"


def readback_counts(trace):
    """Only count host ATen calls inside cache._attend_prepared on its CPU thread."""
    raw = json.loads(trace.read_text())
    events = list(timed_events(raw["traceEvents"] if isinstance(raw, dict) else raw))
    roi = [e for e in events if e["name"] == w1.ROI]
    if len(roi) != 1:
        raise ValueError("missing or ambiguous first-token window")
    r = roi[0]
    spans = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in events
        if e["name"] == READ
        and (e["pid"], e["tid"]) == (r["pid"], r["tid"])
        and r["ts"] <= e["ts"] < r["ts"] + r["dur"]
    )
    starts = [s for s, _ in spans]
    per_window = [Counter() for _ in spans]
    lengths = Counter()
    for e in events:
        if (e["pid"], e["tid"]) != (r["pid"], r["tid"]) or e["name"] not in {
            "aten::index_select",
            "aten::index_copy_",
        }:
            continue
        i = bisect_right(starts, e["ts"]) - 1
        if i < 0 or e["ts"] + e["dur"] > spans[i][1] + 0.01:
            continue
        per_window[i][e["name"]] += 1
        if e["name"] == "aten::index_select":
            args = e.get("args", {})
            shape = next(
                (
                    v
                    for k, v in args.items()
                    if k.lower().replace("_", " ") in {"input dims", "input shapes", "input shape"}
                ),
                None,
            )
            # index_select(input, dim, index): the index length is 128 for K/V and 32 for Q.
            nums = re.findall(r"\d+", str(shape))
            lengths[nums[-1] if nums else "unknown"] += 1
    return dict(
        read_windows=len(spans),
        index_lengths=dict(lengths),
        per_read_histogram=dict(
            Counter(f"{c['aten::index_select']},{c['aten::index_copy_']}" for c in per_window)
        ),
    )


def audit(args):
    result, ops = {}, []
    captured = json.loads((args.capture / "captures.json").read_text())
    for arm in ("A", "B"):
        folder = args.capture / arm
        traces = list(folder.rglob("trace_view.json"))
        if not traces:
            from torch_npu.profiler.profiler import analyse

            analyse(str(folder.resolve()), max_process_number=1)
            traces = list(folder.rglob("trace_view.json"))
        if len(traces) != 1:
            raise RuntimeError(f"expected one trace_view.json under {folder}")
        trace = traces[0]
        counts = readback_counts(trace)
        records, window = w1.trace_summary(trace, arm)
        ops.extend(records)
        expected = {"3,1": 96} if arm == "A" else {"0,0": 96}
        route = (captured[arm]["prefill_sdpa"], captured[arm]["prefill_fia"])
        fia_tasks = sum(
            op["count"]
            for op in records
            if op["side"] == "device" and "fusedinferattention" in op["op"].lower()
        )
        ok = (
            captured[arm]["matches_clean"]
            and counts["per_read_histogram"] == expected
            and route == ((96, 0) if arm == "A" else (0, 96))
            and (arm == "A" or fia_tasks > 0)
        )
        if arm == "A" and counts["index_lengths"] != {"128": 192, "32": 96}:
            ok = False
        result[arm] = dict(
            **counts,
            window=window,
            status="PASS" if ok else "REVIEW_TRACE",
            trace=str(trace),
            sdpa=route[0],
            fia=route[1],
            device_fia_named_tasks=fia_tasks,
            matches_clean=captured[arm]["matches_clean"],
        )
    write_csv(args.out / "ops.csv", ops)
    w1.save(args.out / "audit.json", result)
    return all(r["status"] == "PASS" for r in result.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bench", "profile", "audit"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--capture", type=Path, help="profile result directory (audit)")
    p.add_argument("--bench", type=Path, help="matching completed bench directory (profile)")
    p.add_argument("--rounds", type=int, default=4, help="HIT pairs per case; 2 pairs per control")
    p.add_argument("--cases", choices=["W1", "W3"], nargs="+", default=["W1", "W3"])
    p.add_argument("--seed", type=int, default=w1.SEED)
    args = p.parse_args()
    if args.mode == "audit":
        if not args.capture or not (args.capture / "captures.json").is_file():
            p.error("--capture must contain captures.json")
        args.out.mkdir(parents=True, exist_ok=False)
        return int(not audit(args))
    if (
        not args.checkpoint
        or not args.checkpoint.is_dir()
        or args.rounds < 2
        or len(set(args.cases)) != len(args.cases)
    ):
        p.error("use a local checkpoint, distinct cases and at least two paired rounds")
    if args.mode == "profile" and (not args.bench or not (args.bench / "runs.json").is_file()):
        p.error("profile requires --bench with unprofiled W1 results")
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    env = dict(
        git=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True
        ).strip(),
        checkpoint=str(args.checkpoint.resolve()),
        chip=torch.npu.get_device_name(0),
        visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        seed=args.seed,
        hf32=bool(torch.npu.matmul.allow_hf32),
        precision="BF16",
        loops=4,
        chunk=CHUNK,
        block=16,
        outputs=128,
        affinity=sorted(os.sched_getaffinity(0)),
        task_queue=os.environ.get("TASK_QUEUE_ENABLE"),
    )
    w1.save(args.out / "environment.json", env)
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    if args.mode == "bench":
        return int(not benchmark(args, model))
    previous = json.loads((args.bench / "environment.json").read_text())
    changed = [key for key in env if key != "affinity" and env[key] != previous.get(key)]
    if changed:
        raise ValueError(
            f"profiling differs from clean benchmark in {changed}; see environment.json"
        )
    runs = json.loads((args.bench / "runs.json").read_text())
    captures = {}
    for arm in ("A", "B"):
        clean = [r for r in runs if (r["case"], r["state"], r["arm"]) == ("W1", "HIT", arm)]
        if not clean:
            raise ValueError(f"missing W1 HIT {arm} baseline")
        folder = args.out / arm
        folder.mkdir()
        row = run_arm(model, WORKLOADS["W1"], args.seed, arm, "HIT", folder)
        row["matches_clean"] = all(
            row["target_sha256"] == r["target_sha256"]
            and row["donor_sha256"] == r["donor_sha256"]
            and row["first_token"] == r["tokens"][0][0]
            for r in clean
        )
        captures[arm] = row
        w1.save(args.out / "captures.json", captures)
    return int(not all(r["matches_clean"] for r in captures.values()))


if __name__ == "__main__":
    with torch.inference_mode():
        raise SystemExit(main())
