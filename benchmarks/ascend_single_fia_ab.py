"""Whole-model, same-card A/B for single prefix-hit suffixes (W1 and W3)."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import torch

from benchmarks import ascend_w1_ttft as w1
from benchmarks.ascend_prefix_benefit import WORKLOADS, workload_inputs
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.ascend_single_fia_report import csv_pairs, first_diff, summarize
from benchmarks.ascend_single_fia_trace import (
    FUSED,
    PAGED,
    READ,
    WRITE,
    operator_changes,
    readback_counts,
)
from benchmarks.ascend_varlen_prefill import batch_run
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.kernels.ascend_attention import AscendPagedPrefill
from vllm_rlt.models import OuroForCausalLM

CHUNK = 256
STATES = ("HIT", "OFF", "MISS")


class LegacySingleGuard(AscendPagedPrefill):
    """Replay deb103d's first rejection on the same checkout, only in benchmark A."""

    def __call__(self, q, keys, values, layer, batch):
        if not batch.packed_ranges or len(batch.packed_ranges) < 2:
            return None
        return super().__call__(q, keys, values, layer, batch)


def run_arm(model, work, seed, arm, state, capture=None, *, run_batch=batch_run):
    blocks = 2 * 4 * math.ceil((work.length + work.outputs - 1) / 16)
    cache_config = CacheConfig(
        block_size=16, num_blocks=blocks, enable_prefix_caching=state != "OFF"
    )
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=cache_config,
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
            setup = run_batch(engine, prompts, sample, tag=tag)
            if setup["issues"] or (tag == "primer" and setup["hit_tokens"]):
                raise RuntimeError(f"invalid {tag}: hits={setup['hit_tokens']} {setup['issues']}")

        hits = work.prefix if state == "HIT" else 0
        spans = [(s, min(CHUNK, work.length - s)) for s in range(hits, work.length, CHUNK)]
        per_chunk = cache.num_layers * cache.storage_depths
        expected_fia = sum(
            per_chunk for s, n in spans if arm == "B" and hits and s >= hits and n > 1
        )
        expected_decode = (params.max_tokens - 1) * per_chunk
        expected_sdpa = len(spans) * per_chunk - expected_fia
        info = dict(
            target_sha256=w1.digest(targets[0]),
            donor_sha256=w1.digest(donor),
            arm=arm,
            state=state,
            pool_blocks=blocks,
            config=dict(
                workload=asdict(work),
                cache=asdict(cache_config),
                scheduler=asdict(engine.scheduler.config),
                execution=asdict(engine.execution_config),
                exit=asdict(engine.exit_config),
                stage=asdict(engine.stage_config),
                sampling=asdict(params),
                attention_backend="ascend_eager",
                warm_seed=~seed,
                seed=seed,
                primer_outputs=1,
                warm_target_outputs=params.max_tokens,
            ),
        )
        if capture is not None:
            # target_run scopes the profiler to submit -> first token, then aborts.
            with ExitStack() as stack:
                w1.instrument(stack, cache, "_attend_prepared", READ)
                w1.instrument(stack, cache, "_write_prepared", WRITE)
                w1.instrument(stack, AscendPagedPrefill, "__call__", PAGED)
                w1.instrument(stack, cache.attention.packed_pool_prefill, "fused_attention", FUSED)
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
        row = run_batch(engine, targets, params, tag="target")
        actual_spans = [(s, n) for batch in row["prefill_batches"] for _, s, n in batch]
        decode_sdpa = kernel.sdpa_calls - before - row["prefill_sdpa_calls"]
        if (
            row["hits"] != [hits]
            or row["hit_tokens"] != hits
            or actual_spans != spans
            or row["fia_calls"] != expected_fia
            or row["prefill_sdpa_calls"] != expected_sdpa
            or decode_sdpa != expected_decode
        ):
            row["issues"].append(
                f"expected hits={hits}, spans={spans}, "
                f"SDPA/FIA={expected_sdpa}/{expected_fia}, decode SDPA={expected_decode}"
            )
        return dict(
            **info,
            **row,
            prefill_rows=sum(n for _, n in actual_spans),
            decode_sdpa_calls=decode_sdpa,
            expected_decode_sdpa_calls=expected_decode,
            output_sha256=w1.digest(row["tokens"][0]),
        )
    finally:
        engine.close()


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


def report(args, runs):
    expected = {
        (case, i, f"{arm}_{state}")
        for case, i, state, order in plan(args.cases, args.rounds)
        for arm in order
    }
    summary, comparisons = summarize(runs, expected)
    source = (
        getattr(args, "bench", None) if getattr(args, "mode", "bench") == "report" else args.out
    )
    raw_path = source / "runs.json"
    env_path = source / "environment.json"
    summary["source"] = dict(
        runs_path=str(raw_path.resolve()),
        runs_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        measurement_git=json.loads(env_path.read_text())["git"] if env_path.exists() else None,
        has_detailed_completion_records=all("completions" in row for row in runs),
    )
    write_csv(args.out / "comparisons.csv", csv_pairs(comparisons))
    # Preserve the original three A/B pair rows and their column names for reviewers.
    pairs = []
    for r in comparisons:
        state = r["reference"][2:]
        if state == r["candidate"][2:]:
            order = "".join(key[0] for key in r["execution_order"].split(",") if key[2:] == state)
            pairs.append(
                dict(
                    case=r["case"],
                    round=r["round"],
                    state=state,
                    order=order,
                    status=r["round_status"],
                    pair_status=r["pair_status"],
                    first_diff=json.dumps(r["first_diff"]),
                    A_ms=r["reference_ms"],
                    B_ms=r["candidate_ms"],
                    saved_ms=r["saved_ms"],
                    ttft_reduction_pct=r["reduction_pct"],
                )
            )
    write_csv(args.out / "pairs.csv", pairs)
    write_csv(args.out / "summary.csv", summary["summary"])
    w1.save(args.out / "summary.json", summary)
    return summary["status"] == "PASS"


def benchmark(args, model):
    runs = []
    previous = {}
    for case, round_no, state, order in plan(args.cases, args.rounds):
        for arm in order:
            gc.collect()
            torch.npu.empty_cache()
            row = run_arm(model, WORKLOADS[case], args.seed, arm, state)
            row.update(case=case, round=round_no)
            old = previous.setdefault((case, state, arm), row["tokens"][0])
            row["repeat_difference"] = first_diff(old, row["tokens"][0])
            runs.append(row)
            w1.save(args.out / "runs.json", runs)
            print(case, round_no, state, arm, f"{row['ttft_p50_ms']:.2f} ms", flush=True)
    return report(args, runs)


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
        window["host_inclusive_ms"] = sum(op["total_ms"] for op in records if op["side"] == "host")
        window["host_aten_inclusive_ms"] = sum(
            op["total_ms"]
            for op in records
            if op["side"] == "host" and op["op"].startswith("aten::")
        )
        window["cann_api_inclusive_ms"] = sum(
            op["total_ms"] for op in records if op["side"] == "CANN API"
        )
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
            and counts["write_windows"] == 96
            and (
                arm == "A"
                or (
                    fia_tasks > 0
                    and counts["fused_windows"] == counts["paged_windows"] == 96
                    and counts["block_table_host_ops"].get("aten::add", {}).get("count") == 96
                )
            )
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
    write_csv(args.out / "op_deltas.csv", operator_changes(ops))
    w1.save(args.out / "audit.json", result)
    return all(r["status"] == "PASS" for r in result.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bench", "profile", "audit", "report"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--capture", type=Path, help="profile result directory (audit)")
    p.add_argument("--bench", type=Path, help="matching completed bench directory (profile)")
    p.add_argument("--rounds", type=int, default=4, help="HIT pairs per case; 2 pairs per control")
    p.add_argument("--cases", choices=["W1", "W3"], nargs="+", default=["W1", "W3"])
    p.add_argument("--seed", type=int, default=w1.SEED)
    args = p.parse_args()
    cwd = Path(__file__).resolve().parent

    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=cwd)

    sha = git("rev-parse", "HEAD").decode().strip()
    patch = git("diff", "--binary", "HEAD")
    invocation = dict(
        git=sha,
        tracked_patch_sha256=hashlib.sha256(patch).hexdigest() if patch else None,
        argv=sys.orig_argv,
        cwd=os.getcwd(),
        python=sys.version,
        physical_card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        cases=args.cases,
        hit_pairs=args.rounds,
        control_pairs=2,
        seed=args.seed,
    )
    if args.mode in {"bench", "report"} and (
        args.rounds < 2 or len(set(args.cases)) != len(args.cases)
    ):
        p.error("use distinct cases and at least two HIT pairs")
    if args.mode in {"report", "audit"}:
        if args.mode == "audit" and (
            not args.capture or not (args.capture / "captures.json").is_file()
        ):
            p.error("--capture must contain captures.json")
        if args.mode == "report" and (not args.bench or not (args.bench / "runs.json").is_file()):
            p.error("--bench must contain runs.json")
        args.out.mkdir(parents=True, exist_ok=False)
        w1.save(args.out / "invocation.json", invocation)
        if args.mode == "audit":
            return int(not audit(args))
        return int(not report(args, json.loads((args.bench / "runs.json").read_text())))
    if not args.checkpoint or not args.checkpoint.is_dir():
        p.error("--checkpoint must be a local model directory")
    if args.mode == "profile" and (not args.bench or not (args.bench / "runs.json").is_file()):
        p.error("profile requires --bench with unprofiled W1 results")
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    env = dict(
        git=sha,
        tracked_patch_sha256=invocation["tracked_patch_sha256"],
        files_sha256=fingerprint(args.checkpoint),
        model_config=json.loads((args.checkpoint / "config.json").read_text()),
        host=os.uname().nodename,
        local_device=str(device),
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
        runtime_env={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "ASCEND_HOME_PATH",
                "ASCEND_LAUNCH_BLOCKING",
                "ASCEND_DEVICE_ID",
            )
        },
    )
    w1.save(args.out / "invocation.json", invocation)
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
