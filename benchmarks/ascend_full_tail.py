"""Two same-card W3 pairs isolating publication of a fully written prompt tail."""

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from threading import Lock
from unittest.mock import patch

import torch

from benchmarks.ascend_prefix_benefit import WORKLOADS, workload_inputs
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.ascend_single_fia_report import first_diff
from benchmarks.ascend_varlen_prefill import batch_run
from benchmarks.ascend_w1_ttft import digest, save
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroForCausalLM

WORK = WORKLOADS["W3"]
SEED = 797543261
PAGE, CHUNK, DEPTHS = 16, 256, 4
POOL = 2 * DEPTHS * math.ceil((WORK.length + WORK.outputs - 1) / PAGE)
ORDERS = ("AB", "BA")


def snapshot(cache, tokens):
    """Read the index directly. An extra lookup would poll events and change LRU order."""
    groups = []
    for key in cache._prefix_keys(tokens):
        if key not in cache._prefixes:
            break
        groups.append(cache._prefixes[key])
    return tuple(groups)


def drained(cache):
    owners = Counter(b for group in cache._prefixes.values() for b in group)
    free = set(cache._free_blocks)
    return dict(
        live_requests=len(cache._allocations),
        live_blocks=cache.num_used_blocks,
        cache_only_blocks=len(owners),
        raw_free_blocks=len(free),
        pending_publications=len(cache._pending_prefixes),
        refs_match=all(n == owners[b] for b, n in enumerate(cache._refs)),
        free_list_matches=(
            len(free) == len(cache._free_blocks)
            and free == set(range(cache.num_blocks)) - owners.keys()
        ),
    )


def score_evidence(logits, tokens):
    # Host copies and diagnostics happen after the last target token and synchronization.
    rows = [x.reshape(-1, x.shape[-1]) for x in logits]
    if len(rows) != len(tokens) or any(len(row) != 1 for row in rows):
        raise RuntimeError("cannot align LM head calls with the generated sequence")
    scores = torch.stack([row[0].cpu().float() for row in rows])
    values, indices = scores.topk(5)
    return [
        dict(
            selected_id=t,
            selected_logit=float(scores[i, t]),
            top_ids=indices[i].tolist(),
            top_logits=values[i].tolist(),
            top2_margin=float(values[i, 0] - values[i, 1]),
        )
        for i, t in enumerate(tokens)
    ]


def exercise(engine, arm, seed, cache_config):
    cache = engine.cache_manager
    if cache.attention.packed_pool_prefill is None or cache.storage_depths != DEPTHS:
        raise RuntimeError("expected four KV planes and paged FIA")
    warm, warm_targets, _ = workload_inputs(WORK, ~seed, engine.model.config.vocab_size)
    donor, targets, _ = workload_inputs(WORK, seed, engine.model.config.vocab_size)
    primer = donor[: WORK.prefix]
    if len(targets) != 1 or targets[0][: len(primer)] != primer:
        raise ValueError("W3 fixture must have one target with the complete primer prefix")
    params = SamplingParams(
        temperature=0,
        min_loops=4,
        max_loops=4,
        max_tokens=WORK.outputs,
        exit_threshold=1.0,
        ignore_eos=True,
    )
    one = replace(params, max_tokens=1)
    publish = cache.publish_prefix
    allocate = cache.allocate
    observed, stages = {}, {}
    issues = []

    def publish_arm(request_id, tokens, length, event=None):
        # Reproduce 15944c5's donor-side limit. KV coverage, event handling and lookup are shared.
        extent = min(length, len(tokens) - 1) if arm == "A" else length
        return publish(request_id, tokens, extent, event)

    def observe_admission(request_id, *args, prefix=(), **kwargs):
        admitted = allocate(request_id, *args, prefix=prefix, **kwargs)
        if admitted and request_id in ("primer-0", "target-0"):
            observed[request_id] = (
                cache._allocations[request_id],
                tuple(prefix),
                dict(Counter(cache._refs[b] for group in prefix for b in group)),
            )
        return admitted

    with (
        patch.object(cache, "publish_prefix", publish_arm),
        patch.object(cache, "allocate", observe_admission),
    ):
        for tag, prompts, sample in (
            ("warm-donor", [warm], one),
            ("warm", warm_targets, params),
            ("primer", [primer], one),
        ):
            stages[tag] = batch_run(engine, prompts, sample, tag=tag)
        groups = snapshot(cache, primer)
        primer_alloc, primer_hit, _ = observed["primer-0"]
        coverage = [[w.prefix for w in plane] for plane in primer_alloc.written]
        cache_only = cache.exclusive_prefix_blocks(groups)
        primer_drain = drained(cache)
        logits = []

        def remember(module, inputs, output):
            logits.append(output)

        kernel = cache.attention.kernel
        sdpa_before = kernel.sdpa_calls
        with engine.model.lm_head.register_forward_hook(remember):
            target = batch_run(engine, targets, params, tag="target")
        decode_sdpa = kernel.sdpa_calls - sdpa_before - target["prefill_sdpa_calls"]
        target_alloc, borrowed, refs = observed["target-0"]
        target_drain = drained(cache)

    for tag, row in (*stages.items(), ("target", target)):
        issues.extend(f"{tag}: {issue}" for issue in row["issues"])
    expected = WORK.prefix - (PAGE if arm == "A" else 0)
    spans = [(start, n) for batch in target["prefill_batches"] for _, start, n in batch]
    expected_spans = [(s, min(CHUNK, WORK.length - s)) for s in range(expected, WORK.length, CHUNK)]
    physical = {b for group in groups for b in group}
    published_tables = tuple(zip(*primer_alloc.block_tables))[: len(groups)]
    target_tables = tuple(zip(*target_alloc.block_tables))[: len(groups)]
    checks = dict(
        primer_cold=not primer_hit
        and stages["primer"]["hits"] == [0]
        and not stages["primer"]["hit_tokens"],
        all_planes_written=all(n == len(primer) for plane in coverage for n in plane),
        published=len(groups) * PAGE == expected and groups == published_tables,
        cache_holds_pages=cache_only == len(physical) == len(groups) * DEPTHS,
        target_reuses_pages=borrowed == groups == target_tables and refs == {2: len(physical)},
        target_hits=target["hits"] == [expected] and target["hit_tokens"] == expected,
        target_chunks=spans == expected_spans,
        attention_route=target["fia_calls"] == len(expected_spans) * cache.num_layers * DEPTHS
        and target["prefill_sdpa_calls"] == 0
        and decode_sdpa == (WORK.outputs - 1) * cache.num_layers * DEPTHS,
        drained=all(
            r["refs_match"]
            and r["free_list_matches"]
            and not r["live_requests"]
            and not r["live_blocks"]
            and not r["pending_publications"]
            for r in (primer_drain, target_drain)
        ),
    )
    tokens = target["tokens"][0]
    scores = score_evidence(logits, tokens)
    checks["greedy_scores_match"] = all(
        row["selected_logit"] == row["top_logits"][0] for row in scores
    )
    issues.extend(name for name, passed in checks.items() if not passed)
    return dict(
        config=dict(
            cache=asdict(cache_config),
            scheduler=asdict(engine.scheduler.config),
            execution=asdict(engine.execution_config),
            sampling=asdict(params),
            layout=cache.layout,
            backend=cache.backend,
            chunk=CHUNK,
            pool=cache.num_blocks,
        ),
        inputs=dict(
            primer_tokens=len(primer),
            target_tokens=len(targets[0]),
            primer_sha256=digest(primer),
            target_sha256=digest(targets[0]),
            warm_donor_sha256=digest(warm),
            warm_target_sha256=digest(warm_targets[0]),
        ),
        arm=arm,
        stages=stages,
        target=target,
        checks=checks,
        issues=issues,
        coverage=coverage,
        published_pages=len(groups),
        published_tokens=len(groups) * PAGE,
        hit_pages=len(borrowed),
        hit_tokens=target["hit_tokens"],
        shared_blocks=len(physical & {b for g in borrowed for b in g}),
        refs_at_target_admission=refs,
        after_primer=primer_drain,
        after_target=target_drain,
        target_chunks=len(spans),
        target_prefill_rows=sum(n for _, n in spans),
        decode_sdpa_calls=decode_sdpa,
        scores=scores,
        metrics=dict(
            primer_ms=1000 * stages["primer"]["wall_s"],
            ttft_ms=target["ttft_p50_ms"],
            tpot_ms=target["tpot_p50_ms"],
            e2e_ms=target["ttft_p50_ms"] + (len(tokens) - 1) * target["tpot_p50_ms"],
        ),
    )


@torch.inference_mode()
def worker(args):
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    if model.config.num_hidden_layers != 24:
        raise ValueError("the A/B requires the 24-layer Ouro checkpoint")
    cache_config = CacheConfig(block_size=PAGE, num_blocks=POOL, enable_prefix_caching=True)
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=cache_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=CHUNK, max_num_batched_tokens=CHUNK
        ),
        execution_config=ExecutionConfig(
            packed_prefill=True, ascend_paged_prefill=True, multi_stream=False, use_uva=False
        ),
    )
    try:
        record = exercise(engine, args.arm, SEED, cache_config)
        save(
            args.out,
            dict(
                **record,
                pid=os.getpid(),
                physical_card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                device=str(device),
                chip=torch.npu.get_device_name(0),
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
                cann=str(get_cann_version()),
                allow_hf32=torch.npu.matmul.allow_hf32,
            ),
        )
    finally:
        engine.close()


def compare(a, b):
    diff = first_diff(a["target"]["tokens"][0], b["target"]["tokens"][0])
    primer_diff = first_diff(a["stages"]["primer"]["tokens"][0], b["stages"]["primer"]["tokens"][0])
    same_fixture = (
        a["inputs"] == b["inputs"]
        and a["config"] == b["config"]
        and a["physical_card"] == b["physical_card"]
    )
    diagnostic = None
    if diff and "a" in diff:
        i = diff["position"] - 1
        diagnostic = {side: row["scores"][i] for side, row in (("A", a), ("B", b))}
    return dict(
        status="FAIL"
        if not same_fixture or a["issues"] or b["issues"]
        else "DIAGNOSTIC"
        if diff or primer_diff
        else "PASS",
        same_fixture=same_fixture,
        first_token_difference=diff,
        primer_difference=primer_diff,
        logits_at_difference=diagnostic,
        metrics={
            k: dict(
                A=v,
                B=b["metrics"][k],
                delta_ms=b["metrics"][k] - v,
                change_pct=100 * (b["metrics"][k] / v - 1),
            )
            for k, v in a["metrics"].items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "B"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if args.arm:
        if not devices.isdecimal():
            parser.error("each worker requires exactly one visible NPU")
        worker(args)
        return
    cards = [card.strip() for card in devices.split(",")]
    if (
        len(cards) != 2
        or not all(card.isdecimal() for card in cards)
        or int(cards[0]) == int(cards[1])
    ):
        parser.error("assign two distinct cards, e.g. ASCEND_RT_VISIBLE_DEVICES=0,1")
    cards = [str(int(card)) for card in cards]
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        checkpoint=str(args.checkpoint.resolve()),
        weights=fingerprint(args.checkpoint),
        seed=SEED,
        orders=ORDERS,
        round_cards=cards,
        commands=[],
    )
    manifest_lock = Lock()
    save(args.out / "manifest.json", manifest)

    def run_round(rnd, order, card):
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=card)
        rows = {}
        for arm in order:
            name = f"round-{rnd}-{arm}"
            path = args.out / (name + ".json")
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.ascend_full_tail",
                "--checkpoint",
                str(args.checkpoint),
                "--arm",
                arm,
                "--out",
                str(path),
            ]
            command = dict(
                round=rnd,
                arm=arm,
                physical_card=card,
                argv=cmd,
                start_utc=datetime.now(timezone.utc).isoformat(),
            )
            with manifest_lock:
                manifest["commands"].append(command)
                save(args.out / "manifest.json", manifest)
            with (args.out / (name + ".log")).open("w") as log:
                try:
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                    exit_code = proc.returncode
                except OSError as exc:
                    print(exc, file=log)
                    exit_code = None
            with manifest_lock:
                command.update(exit_code=exit_code, end_utc=datetime.now(timezone.utc).isoformat())
                save(args.out / "manifest.json", manifest)
            if exit_code != 0:
                return rows, name
            try:
                row = json.loads(path.read_text())
                if (row["physical_card"], row["arm"]) != (card, arm):
                    raise ValueError("worker identity differs from round assignment")
            except (OSError, ValueError, KeyError) as exc:
                with (args.out / (name + ".log")).open("a") as log:
                    print(exc, file=log)
                return rows, name
            rows[rnd, arm] = row
        return rows, None

    runs, pairs, failures, repeat_differences = {}, [], [], {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        rounds = [
            pool.submit(run_round, rnd, order, card)
            for rnd, (order, card) in enumerate(zip(ORDERS, cards, strict=True), 1)
        ]
        for rnd, future in enumerate(rounds, 1):
            rows, failure = future.result()
            runs.update(rows)
            if failure:
                failures.append(failure)
            else:
                pairs.append(
                    dict(
                        round=rnd,
                        order=ORDERS[rnd - 1],
                        physical_card=cards[rnd - 1],
                        **compare(rows[rnd, "A"], rows[rnd, "B"]),
                    )
                )
    if failures:
        save(
            args.out / "summary.json",
            dict(status="INCOMPLETE", failed_workers=failures, pairs=pairs),
        )
        raise SystemExit(f"Failed workers: {', '.join(failures)}. See the corresponding logs.")
    for arm in "AB":
        repeat_differences[arm] = first_diff(*(runs[r, arm]["target"]["tokens"][0] for r in (1, 2)))
    status = (
        "FAIL"
        if any(p["status"] == "FAIL" for p in pairs)
        else (
            "DIAGNOSTIC"
            if any(repeat_differences.values()) or any(p["status"] != "PASS" for p in pairs)
            else "PASS"
        )
    )
    save(
        args.out / "summary.json",
        dict(
            status=status,
            pairs=pairs,
            repeat_differences=repeat_differences,
            paired_median_delta_ms={
                k: median(p["metrics"][k]["delta_ms"] for p in pairs) for k in pairs[0]["metrics"]
            },
        ),
    )
    print(f"{status}: {args.out / 'summary.json'}", flush=True)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
