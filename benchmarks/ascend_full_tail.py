"""Two same-card W3 pairs comparing tail publication or the cost of priming."""

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
from benchmarks.ascend_w1_ttft import digest, save, write_csv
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


def exercise(engine, arm, seed, cache_config, *, primer_cost=False):
    cache = engine.cache_manager
    if cache.attention.packed_pool_prefill is None or cache.storage_depths != DEPTHS:
        raise RuntimeError("expected four KV planes and paged FIA")
    warm, warm_targets, _ = workload_inputs(WORK, ~seed, engine.model.config.vocab_size)
    donor, targets, _ = workload_inputs(WORK, seed, engine.model.config.vocab_size)
    shared = donor[: WORK.prefix]
    if (
        len(donor) != WORK.length
        or len(targets) != 1
        or len(targets[0]) != WORK.length
        or targets[0][: WORK.prefix] != shared
        or targets[0][WORK.prefix] == donor[WORK.prefix]
    ):
        raise ValueError("W3 donor and target must branch immediately after the shared prefix")
    primer = donor if primer_cost and arm == "A" else shared
    legacy_publication = arm == "A" and not primer_cost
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
        extent = min(length, len(tokens) - 1) if legacy_publication else length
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
        nullcontext() if primer_cost else patch.object(cache, "publish_prefix", publish_arm),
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
    expected_published = ((len(primer) - int(legacy_publication)) // PAGE) * PAGE
    expected = min(WORK.prefix, expected_published)
    expected_groups = groups[: expected // PAGE]
    primer_spans = [
        (start, n) for batch in stages["primer"]["prefill_batches"] for _, start, n in batch
    ]
    spans = [(start, n) for batch in target["prefill_batches"] for _, start, n in batch]
    expected_spans = [(s, min(CHUNK, WORK.length - s)) for s in range(expected, WORK.length, CHUNK)]
    physical = {b for group in groups for b in group}
    published_tables = tuple(zip(*primer_alloc.block_tables))[: len(groups)]
    target_tables = tuple(zip(*target_alloc.block_tables))[: len(borrowed)]
    checks = dict(
        primer_cold=not primer_hit
        and stages["primer"]["hits"] == [0]
        and not stages["primer"]["hit_tokens"],
        all_planes_written=all(n == len(primer) for plane in coverage for n in plane),
        primer_chunks=primer_spans
        == [(s, min(CHUNK, len(primer) - s)) for s in range(0, len(primer), CHUNK)],
        published=len(groups) * PAGE == expected_published and groups == published_tables,
        cache_holds_pages=cache_only == len(physical) == len(groups) * DEPTHS,
        target_reuses_pages=borrowed == expected_groups == target_tables
        and refs == {2: len(borrowed) * DEPTHS},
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
    primer_ms = 1000 * stages["primer"]["wall_s"]
    ttft_ms, tpot_ms = target["ttft_p50_ms"], target["tpot_p50_ms"]
    e2e_ms = ttft_ms + (len(tokens) - 1) * tpot_ms
    metrics = dict(primer_ms=primer_ms, ttft_ms=ttft_ms, tpot_ms=tpot_ms, e2e_ms=e2e_ms)
    if primer_cost:
        metrics.update(
            primer_plus_ttft_ms=primer_ms + ttft_ms, primer_plus_e2e_ms=primer_ms + e2e_ms
        )
    return dict(
        experiment="primer-cost" if primer_cost else "tail-publication",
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
            donor_sha256=digest(donor),
            shared_sha256=digest(shared),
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
        primer_prefill_rows=sum(n for _, n in primer_spans),
        primer_chunks=len(primer_spans),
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
        metrics=metrics,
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
        record = exercise(engine, args.arm, SEED, cache_config, primer_cost=args.primer_cost)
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


def compare(a, b, *, primer_cost=False):
    diff = first_diff(a["target"]["tokens"][0], b["target"]["tokens"][0])
    primer_diff = first_diff(a["stages"]["primer"]["tokens"][0], b["stages"]["primer"]["tokens"][0])
    left, right = a["inputs"], b["inputs"]
    if primer_cost:
        # A must consume the whole original donor, B its exact shared slice.
        expected_left = dict(right, primer_tokens=WORK.length, primer_sha256=right["donor_sha256"])
        same_inputs = (
            left == expected_left
            and right["primer_tokens"] == WORK.prefix
            and right["primer_sha256"] == right["shared_sha256"]
        )
    else:
        same_inputs = left == right
    same_fixture = (
        same_inputs and a["config"] == b["config"] and a["physical_card"] == b["physical_card"]
    )
    diagnostic = None
    if diff and "a" in diff:
        i = diff["position"] - 1
        diagnostic = {side: row["scores"][i] for side, row in (("A", a), ("B", b))}
    pair = dict(
        status="FAIL"
        if not same_fixture or a["issues"] or b["issues"]
        else "DIAGNOSTIC"
        if diff or (primer_diff and not primer_cost)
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
    if primer_cost:
        pair["primer_outputs_expected_equal"] = False
        pair["observations"] = {
            row["arm"]: dict(
                primer_hits=row["stages"]["primer"]["hit_tokens"],
                primer_rows=row["primer_prefill_rows"],
                primer_chunks=row["primer_chunks"],
                primer_published_pages=row["published_pages"],
                target_hits=row["hit_tokens"],
                target_rows=row["target_prefill_rows"],
                target_chunks=row["target_chunks"],
                target_fia_calls=row["target"]["fia_calls"],
                output_tokens=len(row["target"]["tokens"][0]),
                drained=row["checks"]["drained"],
            )
            for row in (a, b)
        }
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primer-cost",
        action="store_true",
        help="compare full and prefix-only donors with full publication in both arms",
    )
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
        experiment="primer-cost" if args.primer_cost else "tail-publication",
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
            if args.primer_cost:
                cmd.append("--primer-cost")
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
                if args.primer_cost and row["experiment"] != "primer-cost":
                    raise ValueError("worker did not run the primer-cost experiment")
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
                        **compare(rows[rnd, "A"], rows[rnd, "B"], primer_cost=args.primer_cost),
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
            experiment=manifest["experiment"],
            repeat_differences=repeat_differences,
            paired_median_delta_ms={
                k: median(p["metrics"][k]["delta_ms"] for p in pairs) for k in pairs[0]["metrics"]
            },
        ),
    )
    if args.primer_cost:
        rows = [
            dict(
                round=pair["round"],
                card=pair["physical_card"],
                order=pair["order"],
                arm=arm,
                pair_status=pair["status"],
                run_status=status,
                **pair["observations"][arm],
                **runs[pair["round"], arm]["metrics"],
            )
            for pair in pairs
            for arm in pair["order"]
        ]
        write_csv(args.out / "summary.csv", rows)
    print(f"{status}: {args.out / 'summary.json'}", flush=True)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
