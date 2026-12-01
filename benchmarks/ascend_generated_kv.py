"""Two-turn real-history generated KV experiment. See docs/ascend-generated-kv.md."""

import argparse
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import torch

from benchmarks.ascend_full_tail import drained, snapshot
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.ascend_single_fia_report import first_diff
from benchmarks.ascend_varlen_prefill import batch_run
from benchmarks.ascend_w1_ttft import digest, save, write_csv
from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroForCausalLM


@dataclass(frozen=True)
class Dialogue:
    prompt: int
    generated: int
    suffix: int
    output: int = 128


CASES = {"short": Dialogue(128, 64, 8), "long": Dialogue(1024, 512, 128)}
SEEDS = (
    114281796,
    273728779,
    355234819,
    421559278,
    641794792,
    770929007,
    797543261,
    1179450028,
    1560366951,
    1727668039,
)
PERF_SEED = 797543261
PAGE, CHUNK, DEPTHS, POOL = 16, 256, 4, 896


def sampling(n):
    return SamplingParams(
        max_tokens=n, min_loops=4, max_loops=4, temperature=0, exit_threshold=1.0, ignore_eos=True
    )


def build_engine(model, arm, *, paged=True):
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(
            block_size=PAGE, num_blocks=POOL, enable_prefix_caching=arm != "A"
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=CHUNK, max_num_batched_tokens=CHUNK
        ),
        execution_config=ExecutionConfig(
            packed_prefill=True, ascend_paged_prefill=paged, multi_stream=False, use_uva=False
        ),
    )
    if arm == "B":
        engine._publish_generated_kv = False  # Only the experiment suppresses finish publication.
    return engine


def check_drained(state):
    return (
        state["refs_match"]
        and state["free_list_matches"]
        and not state["live_requests"]
        and not state["live_blocks"]
        and not state["pending_publications"]
    )


def capture_kv(cache, tables, start, end):
    """Diagnostic only. Select the reused interval in logical order, one layer at a time."""
    values = {}
    for depth, table in enumerate(tables):
        pages = table[start // PAGE : end // PAGE]
        indices = torch.tensor(pages, dtype=torch.long, device=cache.device)
        for layer in range(cache.num_layers):
            values[f"d{depth}/l{layer}"] = tuple(
                pool[:, layer].index_select(0, indices).to("cpu", copy=True)
                for pool in (cache.key_cache, cache.value_cache)
            )
    return values


def exercise(engine, arm, case, seed, diag=None, *, paged=True):
    cache = engine.cache_manager
    if (
        cache.enable_prefix_caching != (arm != "A")
        or engine._publish_generated_kv != (arm == "C")
        or (cache.attention.packed_pool_prefill is not None) != paged
        or cache.storage_depths != DEPTHS
    ):
        raise ValueError("unexpected publication policy, depth or attention backend")
    vocab = engine.model.config.vocab_size
    rng = random.Random(seed)
    prompt = rng.choices(range(8, vocab), k=case.prompt)
    suffix = rng.choices(range(8, vocab), k=case.suffix)
    warm = random.Random(~seed).choices(range(8, vocab), k=CHUNK + 32)
    issues = []
    for tag, ids in (("warm-cold", warm[:CHUNK]), ("warm-suffix", warm)):
        warm_run = batch_run(engine, [ids], sampling(2), tag=tag)
        issues.extend(warm_run["issues"])

    observed, publication = {}, {}
    allocate, publish = cache.allocate, cache.publish_generated_prefix

    def observe(rid, *args, prefix=(), **kwargs):
        ok = allocate(rid, *args, prefix=prefix, **kwargs)
        if ok:
            observed[rid] = (cache._allocations[rid], tuple(prefix))
        return ok

    def timed_publish(rid, *args):
        cpu, wall = thread_time_ns(), perf_counter_ns()
        publish(rid, *args)
        publication[rid] = {
            "wall_ms": (perf_counter_ns() - wall) / 1e6,
            "thread_cpu_ms": (thread_time_ns() - cpu) / 1e6,
        }

    def run(tag, tokens, n):
        before = cache.attention.kernel.sdpa_calls
        row = batch_run(engine, [tokens], sampling(n), tag=tag)
        row["decode_sdpa_calls"] = (
            cache.attention.kernel.sdpa_calls - before - row["prefill_sdpa_calls"]
        )
        spans = [(s, k) for batch in row["prefill_batches"] for _, s, k in batch]
        row.update(prefill_rows=sum(k for _, k in spans), chunks=len(spans))
        issues.extend(f"{tag}: {msg}" for msg in row["issues"])
        return row

    with (
        patch.object(cache, "allocate", observe),
        patch.object(cache, "publish_generated_prefix", timed_publish),
    ):
        first = run("first", prompt, case.generated)
        history = prompt + first["tokens"][0]
        second_input = history + suffix
        computed = len(history) - 1
        aligned = computed // PAGE * PAGE
        first_alloc, first_borrowed = observed["first-0"]
        coverage = [[w.prefix for w in plane] for plane in first_alloc.written]
        groups = snapshot(cache, history)
        first_drain = drained(cache)
        only = cache.exclusive_prefix_blocks(groups)
        donor_kv = None
        if diag is not None and arm == "C" and len(groups) * PAGE == aligned:
            # The donor has finished. These cache-owned pages still contain its decode KV.
            donor_kv = capture_kv(cache, zip(*groups), case.prompt, aligned)

        def first_logits(_module, _inputs, output):
            if "logits" not in diag:
                if output.numel() != vocab:
                    raise ValueError("cannot identify single first-token logits row")
                diag["logits"] = output.detach().reshape(-1).float().cpu()
                tables = observed["second-0"][0].block_tables
                diag["kv"] = capture_kv(cache, tables, case.prompt, aligned)

        with (
            engine.model.lm_head.register_forward_hook(first_logits)
            if diag is not None
            else nullcontext()
        ):
            second = run("second", second_input, case.output)
        second_alloc, borrowed = observed["second-0"]
        second_drain = drained(cache)
    expected = {"A": 0, "B": case.prompt // PAGE * PAGE, "C": aligned}[arm]
    layers_depths = cache.num_layers * DEPTHS
    checks = dict(
        first_cold=not first_borrowed and first["hits"] == [0] and first["hit_tokens"] == 0,
        computed=all(n == computed for plane in coverage for n in plane),
        published=len(groups) * PAGE == expected
        and groups == tuple(zip(*first_alloc.block_tables))[: len(groups)],
        cache_owns=only == len({b for g in groups for b in g}) == len(groups) * DEPTHS,
        shared=borrowed == groups == tuple(zip(*second_alloc.block_tables))[: len(borrowed)],
        hits=second["hits"] == [expected] and second["hit_tokens"] == expected,
        resources=check_drained(first_drain) and check_drained(second_drain),
        finish_publications=set(publication) == ({"first-0", "second-0"} if arm == "C" else set()),
    )
    for name, row, length, hit, out in (
        ("first", first, len(prompt), 0, case.generated),
        ("second", second, len(second_input), expected, case.output),
    ):
        spans = [(s, n) for batch in row["prefill_batches"] for _, s, n in batch]
        expected_spans = [(s, min(CHUNK, length - s)) for s in range(hit, length, CHUNK)]
        checks[name + "_spans"] = spans == expected_spans
        # Cold chunk continuations still follow the pre-existing cold SDPA route.
        checks[name + "_attention"] = (
            row["fia_calls"] == (len(spans) * layers_depths if hit and paged else 0)
            and row["prefill_sdpa_calls"] == (0 if hit and paged else len(spans) * layers_depths)
            and row["decode_sdpa_calls"] == (out - 1) * layers_depths
        )
    if diag is not None:
        checks["first_logits_match_selected"] = (
            int(diag["logits"].argmax()) == second["tokens"][0][0]
        )
        if arm == "C":
            checks["donor_decode_kv_preserved_at_first_logits"] = donor_kv is not None and all(
                torch.equal(x.view(torch.int16), y.view(torch.int16))
                for key, pair in donor_kv.items()
                for x, y in zip(pair, diag["kv"][key], strict=True)
            )
    issues.extend(k for k, v in checks.items() if not v)
    metrics = {}
    for label, row in (("first", first), ("second", second)):
        metrics[label + "_ttft_ms"] = row["ttft_p50_ms"]
        metrics[label + "_tpot_ms"] = row["tpot_p50_ms"]
        metrics[label + "_e2e_ms"] = (
            row["ttft_p50_ms"] + (len(row["tokens"][0]) - 1) * row["tpot_p50_ms"]
        )
    metrics["two_turn_e2e_ms"] = metrics["first_e2e_ms"] + metrics["second_e2e_ms"]
    metrics["two_turn_wall_ms"] = (first["wall_s"] + second["wall_s"]) * 1000
    new_groups = groups[case.prompt // PAGE :]
    return dict(
        arm=arm,
        seed=seed,
        workload=asdict(case),
        prompt=prompt,
        suffix=suffix,
        second_input_sha256=digest(second_input),
        first=first,
        second=second,
        checks=checks,
        issues=issues,
        first_written_frontiers=coverage,
        first_computed_tokens=min(min(p) for p in coverage),
        first_published_tokens=len(groups) * PAGE,
        first_published_pages=len(groups),
        extra_generated_pages=len(new_groups),
        extra_physical_blocks=len({b for g in new_groups for b in g}),
        first_cache_only_blocks=only,
        warm_input_sha256=digest(warm),
        second_borrowed_groups=borrowed,
        first_drain=first_drain,
        second_drain=second_drain,
        publication=publication,
        metrics=metrics,
    )


def compare(a, b):
    d1, d2 = (first_diff(a[t]["tokens"][0], b[t]["tokens"][0]) for t in ("first", "second"))
    same = (
        a["prompt"] == b["prompt"]
        and a["suffix"] == b["suffix"]
        and a["second_input_sha256"] == b["second_input_sha256"]
        and not d1
    )
    status = "FAIL" if a["issues"] or b["issues"] else "DIAGNOSTIC" if not same or d2 else "PASS"
    return dict(
        pair=a["arm"] + "/" + b["arm"],
        status=status,
        same_second_input=bool(same),
        first_difference=d1,
        second_difference=d2,
        metrics={
            k: dict(
                baseline_ms=v,
                candidate_ms=b["metrics"][k],
                delta_ms=b["metrics"][k] - v,
                saved_pct=100 * (1 - b["metrics"][k] / v),
            )
            for k, v in a["metrics"].items()
            if v > 0
        }
        if same
        else {},
    )


def compare_round(rows):
    pairs = [
        compare(rows[left], rows[right])
        for left, right in ("AB", "BC", "AC")
        if left in rows and right in rows
    ]
    same_history = len(rows) == 3 and all(p["same_second_input"] for p in pairs)
    if not same_history:
        for p in pairs:
            p["metrics"] = {}
            if p["status"] == "PASS":
                p["status"] = "DIAGNOSTIC"
    return same_history, pairs


def numeric_report(ref, target, *, same):
    a, b = ref["logits"], target["logits"]
    report = {
        "same_second_input": same,
        "top1_ids": [int(a.argmax()), int(b.argmax())],
        "top1_equal": bool(a.argmax() == b.argmax()) if same else None,
    }
    if not same:
        return report
    logit_error = float((a - b).abs().max())
    finite = math.isfinite(logit_error)
    report["logits_max_abs"] = logit_error if finite else None
    report["logits_equal"] = torch.equal(a, b)
    errors = {}
    for key, pair in target["kv"].items():
        errors[key] = {}
        for kind, x, y in zip(("k", "v"), ref["kv"][key], pair, strict=True):
            delta = (x.float() - y.float()).abs()
            maximum, mean = float(delta.max()), float(delta.mean())
            finite = finite and math.isfinite(maximum) and math.isfinite(mean)
            errors[key][kind] = dict(
                max_abs=maximum if math.isfinite(maximum) else None,
                mean_abs=mean if math.isfinite(mean) else None,
                bitwise_equal=torch.equal(x.view(torch.int16), y.view(torch.int16)),
            )
    report["kv"] = errors
    report["finite"] = finite
    report["kv_bitwise_equal"] = all(
        e["bitwise_equal"] for plane in errors.values() for e in plane.values()
    )
    return report


@torch.inference_mode()
def worker(args, out):
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    if model.config.num_hidden_layers != 24:
        raise ValueError("expected 24-layer Ouro")
    references = {}
    for arm in "ABC" if args.mode == "diagnose" else args.arm:
        engine = build_engine(model, arm)
        try:
            diag = {} if args.mode == "diagnose" else None
            row = exercise(engine, arm, CASES[args.case], args.seed, diag)
            row.update(
                physical_card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                pid=os.getpid(),
                device=str(device),
                chip=torch.npu.get_device_name(0),
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
                cann=str(get_cann_version()),
                execution=asdict(engine.execution_config),
                scheduler=asdict(engine.scheduler.config),
                pool=engine.cache_manager.num_blocks,
                layout=engine.cache_manager.layout,
                page=PAGE,
                chunk=CHUNK,
                depths=DEPTHS,
                precision="bf16",
                hf32=torch.npu.matmul.allow_hf32,
                first_sampling=asdict(sampling(CASES[args.case].generated)),
                second_sampling=asdict(sampling(CASES[args.case].output)),
            )
            if diag is not None:
                torch.save(diag["logits"], out / f"{arm}-first-logits.pt")
                for ref_arm, (ref_data, ref_row) in references.items():
                    evidence = numeric_report(
                        ref_data, diag, same=compare(ref_row, row)["same_second_input"]
                    )
                    if evidence.get("finite") is False:
                        row["issues"].append("nonfinite KV or logits")
                    save(out / f"{ref_arm}-{arm}-numeric.json", evidence)
                if arm != "C":
                    references[arm] = (diag, row)
            save(out / f"{arm}.json", row)
        finally:
            engine.close()
        del engine, diag


def assignments(mode, cards):
    if mode == "perf":
        jobs = [
            (case, r, PERF_SEED, order)
            for case in CASES
            for r, order in enumerate(("ABC", "CBA"), 1)
        ]
        return [(cards[i % len(cards)], *job) for i, job in enumerate(jobs)]
    # Start the long run immediately. Prefer empty or less-loaded cards for the remaining seeds.
    loads = dict.fromkeys(cards, 0)
    plan = []
    for name, seed in [("long", PERF_SEED), *(("short", s) for s in SEEDS)]:
        card = min(loads, key=loads.get)
        case = CASES[name]
        loads[card] += 2 * (case.prompt + case.generated) + case.suffix + case.output
        plan.append((card, name, 1, seed, "ABC"))
    return plan


def launch(args):
    cards = [
        s.strip() for s in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    ]
    if (
        not cards
        or not all(c.isdecimal() for c in cards)
        or len(set(map(int, cards))) != len(cards)
    ):
        raise ValueError("expected distinct physical NPU IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = assignments(args.mode, cards)
    save(
        args.out / "manifest.json",
        dict(
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            changes=subprocess.check_output(["git", "status", "--short"], text=True),
            checkpoint=str(args.checkpoint.resolve()),
            weights=fingerprint(args.checkpoint),
            argv=sys.argv,
            mode=args.mode,
            plan=plan,
            plan_fields=["physical_card", "case", "round", "seed", "order"],
        ),
    )

    def on_card(card):
        completed = []
        for physical, case, r, seed, order in plan:
            if physical != card:
                continue
            folder = args.out / f"{case}-r{r}-s{seed}-card{card}"
            folder.mkdir()
            errors = []
            for arm in ["ABC"] if args.mode == "diagnose" else order:
                cmd = [
                    sys.executable,
                    "-m",
                    "benchmarks.ascend_generated_kv",
                    args.mode,
                    "--checkpoint",
                    str(args.checkpoint),
                    "--out",
                    str(folder),
                    "--case",
                    case,
                    "--seed",
                    str(seed),
                    "--arm",
                    arm,
                ]
                print(f"card {card} {case} round {r} seed {seed}: {arm}", flush=True)
                with (folder / f"{arm}.log").open("w") as log:
                    print("+", cmd, file=log, flush=True)
                    try:
                        proc = subprocess.run(
                            cmd,
                            env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=card),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    except OSError as exc:
                        errors.append(f"{arm}: {exc}")
                        print(exc, file=log)
                        continue
                if proc.returncode:
                    errors.append(f"{arm} exit {proc.returncode}")
            rows = {}
            for arm in order:
                try:
                    row = json.loads((folder / f"{arm}.json").read_text())
                    if (row["arm"], row["physical_card"], row["seed"]) != (arm, card, seed):
                        raise ValueError("worker identity mismatch")
                    rows[arm] = row
                except (OSError, ValueError, KeyError) as exc:
                    errors.append(str(exc))
            same_history, pairs = compare_round(rows)
            if args.mode == "diagnose":
                for pair in pairs:
                    pair.pop("metrics")
            completed.append(
                dict(
                    case=case,
                    round=r,
                    order=order,
                    seed=seed,
                    card=card,
                    directory=folder.name,
                    all_three_histories_match=same_history,
                    errors=errors,
                    pairs=pairs,
                )
            )
        return completed

    active = list(dict.fromkeys(p[0] for p in plan))
    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        results = [r for group in pool.map(on_card, active) for r in group]
    statuses = [p["status"] for r in results for p in r["pairs"]]
    repeats = []
    if args.mode == "perf":
        for case in CASES:
            groups = sorted((r for r in results if r["case"] == case), key=lambda r: r["round"])
            if any(r["errors"] for r in groups):
                continue
            for arm in "ABC":
                rows = [
                    json.loads((args.out / r["directory"] / f"{arm}.json").read_text())
                    for r in groups
                ]
                for turn in ("first", "second"):
                    diff = first_diff(*(row[turn]["tokens"][0] for row in rows))
                    if diff:
                        repeats.append(dict(case=case, arm=arm, turn=turn, difference=diff))
    for result in results:
        for pair in result["pairs"]:
            if pair["status"] == "PASS" and any(
                change["case"] == result["case"] and change["arm"] in pair["pair"]
                for change in repeats
            ):
                pair["status"] = "DIAGNOSTIC"
                pair["repeat_divergence"] = True
    status = (
        "INCOMPLETE"
        if any(r["errors"] for r in results)
        else "FAIL"
        if "FAIL" in statuses
        else "DIAGNOSTIC"
        if repeats or "DIAGNOSTIC" in statuses
        else "PASS"
    )
    summary = dict(status=status, mode=args.mode, results=results, repeat_differences=repeats)
    if args.mode == "perf":
        summary["paired_medians"] = []
        for case in CASES:
            for name in ("A/B", "B/C", "A/C"):
                for tier in ("PASS", "DIAGNOSTIC"):
                    selected = [
                        p["metrics"]
                        for r in results
                        if r["case"] == case and not r["errors"]
                        for p in r["pairs"]
                        if p["pair"] == name and p["status"] == tier and p["metrics"]
                    ]
                    if selected:
                        for metric in selected[0]:
                            summary["paired_medians"].append(
                                dict(
                                    case=case,
                                    pair=name,
                                    tier=tier,
                                    pairs=len(selected),
                                    metric=metric,
                                    median_delta_ms=median(v[metric]["delta_ms"] for v in selected),
                                    median_saved_pct=median(
                                        v[metric]["saved_pct"] for v in selected
                                    ),
                                )
                            )
        if summary["paired_medians"]:
            write_csv(args.out / "paired.csv", summary["paired_medians"])
    save(args.out / "summary.json", summary)
    print(f"{args.mode}: {status} ({args.out})", flush=True)
    return 0 if status == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("perf", "diagnose"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "B", "C", "ABC"), help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=tuple(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arm:
        if (
            not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal()
            or not args.case
            or args.seed is None
        ):
            parser.error("each worker needs exactly one card, one case and a seed")
        worker(args, args.out)
    else:
        raise SystemExit(launch(args))


if __name__ == "__main__":
    main()
