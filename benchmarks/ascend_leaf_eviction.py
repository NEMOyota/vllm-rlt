"""Compare the original LRU and upstream #217 in separate checkouts on the same card."""

import argparse
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from benchmarks.ascend_full_tail import drained
from benchmarks.ascend_generated_kv import check_drained, sampling
from benchmarks.ascend_prefix_resident_capacity import fingerprint
from benchmarks.ascend_single_fia_report import first_diff
from benchmarks.ascend_w1_ttft import save
from vllm_rlt import CacheConfig, ExecutionConfig, SchedulerConfig
from vllm_rlt.core import kv_cache_manager
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroConfig, OuroForCausalLM
from vllm_rlt.request import RequestPhase

BASE = "e9a7e39f15671c0e5e7159182be0d96b2c039d2c"
UPSTREAM = "24624ad352398ffb4d7bfc5e5a4b8be7e80c5101"
ROOT = Path(__file__).resolve().parents[1]
POOLS = {"light": 44, "medium": 40, "heavy": 32}
PAGE, DEPTHS, SEED = 16, 4, 797543261


def inventory(cache, histories):
    """Count resident and root-reachable index entries without touching their LRU timestamps."""
    known, reachable, chains = set(), set(), {}
    for name, tokens in histories.items():
        keys = list(cache._prefix_keys(tokens))
        known.update(keys)
        positions = [i for i, key in enumerate(keys, 1) if key in cache._prefixes]
        leading = 0
        for key in keys:
            if key not in cache._prefixes:
                break
            leading += 1
            reachable.add(key)
        chains[name] = dict(resident_positions=positions, reachable=leading)
    entries = set(cache._prefixes)
    return dict(
        entries=len(entries),
        reachable=len(reachable),
        unreachable=len(entries - reachable),
        unknown=len(entries - known),
        chains=chains,
    )


@contextmanager
def pressure_audit(cache, histories):
    """Count blocks reaching zero references during the claim, before reallocation."""
    claim, drop = cache._claim, cache._drop_refs
    calls = []

    def observe(count):
        freed = []

        def release(blocks):
            blocks = tuple(blocks)
            release_candidates = [b for b in blocks if cache._refs[b] == 1]
            drop(blocks)
            freed.extend(b for b in release_candidates if cache._refs[b] == 0)

        with patch.object(cache, "_drop_refs", release):
            result = claim(count)
        calls.append(
            dict(
                requested=count,
                success=result is not None,
                freed_blocks=freed,
                index_after_claim=inventory(cache, histories),
            )
        )
        return result

    with patch.object(cache, "_claim", observe):
        yield calls


def request(engine, rid, tokens, output, *, on_first=None):
    sample = sampling(output)
    cache = engine.cache_manager
    strategy = getattr(cache.attention, "packed_pool_prefill", None)
    before_fia = strategy.calls if strategy else 0
    before_hits = cache.prefix_hits
    spans = []
    first = finished = None
    engine.model_runner.synchronize()
    start = perf_counter()
    engine.add_request(rid, tokens, sample)
    while engine.has_unfinished_requests():
        result = engine.step()
        now = perf_counter()
        for out in result:
            if out.request_id != rid:
                raise RuntimeError("unexpected concurrent output")
            if first is None and out.token_ids:
                first = now
                if on_first is not None:
                    on_first()
            if out.finished:
                finished = out
        schedule = engine.last_schedule
        if schedule and schedule.phase == RequestPhase.PREFILL:
            spans.extend((item.token_start, item.token_count) for item in schedule.requests)
    engine.model_runner.synchronize()
    if first is None or finished is None:
        raise RuntimeError(f"missing output for {rid}")
    return dict(
        tokens=finished.token_ids,
        exit_depths=finished.exit_depths,
        finish_reason=finished.finish_reason,
        ttft_ms=(first - start) * 1000,
        wall_ms=(perf_counter() - start) * 1000,
        hits=cache.prefix_hits - before_hits,
        spans=spans,
        prefill_rows=sum(n for _, n in spans),
        fia_calls=strategy.calls - before_fia if strategy else None,
    )


def clear_warmup(cache):
    cache.poll_prefixes()
    if not check_drained(drained(cache)):
        raise RuntimeError("warmup did not drain")
    while cache._prefixes:
        blocks = (
            cache._evict_prefix()
            if hasattr(cache, "_evict_prefix")
            else cache._prefixes.popitem(last=False)[1]
        )
        cache._drop_refs(blocks)
    if any(cache._refs) or len(set(cache._free_blocks)) != cache.num_blocks:
        raise RuntimeError("warmup retained physical pages")


def exercise(engine, policy, size):
    cache = engine.cache_manager
    if hasattr(cache, "_evict_prefix") != (policy == "leaf"):
        raise RuntimeError("eviction policy does not match the loaded runtime")
    if (
        not engine._publish_generated_kv
        or cache.num_blocks != POOLS[size]
        or cache.storage_depths != 4
    ):
        raise RuntimeError("expected the selected fixed pool and generated-page publication")
    vocab = engine.model.config.vocab_size
    rng = random.Random(SEED)
    prompt = rng.choices(range(8, vocab), k=32)
    cold = rng.choices(range(8, vocab), k=96)
    cold[0] = 1 if prompt[0] != 1 else 2
    suffix = rng.choices(range(8, vocab), k=7)
    warm = random.Random(~SEED).choices(range(8, vocab), k=144)
    request(engine, "warm-cold", warm[:104], 2)
    request(engine, "warm-hit", warm[:64] + warm[104:], 2)
    clear_warmup(cache)

    donor = request(engine, "donor", prompt, 65)
    history = prompt + donor["tokens"]
    paths = {"donor": history, "pressure": cold}
    before = inventory(cache, paths)
    donor_drain = drained(cache)
    donor_groups = dict(cache._prefixes)
    with pressure_audit(cache, paths) as claims:
        pressure = request(engine, "pressure", cold, 1)
    after = inventory(cache, paths)
    pressure_drain = drained(cache)
    evicted_keys = donor_groups.keys() - cache._prefixes.keys()
    retired = {b for key in evicted_keys for b in donor_groups[key]}
    freed = [b for claim in claims for b in claim["freed_blocks"]]
    expected_evictions = 12 - cache.num_blocks // DEPTHS
    survivors = 6 - expected_evictions
    leading = survivors if policy == "leaf" else 0
    positions = (
        list(range(1, survivors + 1))
        if policy == "leaf"
        else list(range(expected_evictions + 1, 7))
    )
    # The target is still live after its first sample. Inspect its ownership
    # after taking the TTFT timestamp, outside the latency comparison.
    admission = {}

    def inspect_live():
        allocation = cache._allocations["revisit"]
        n = allocation.reused_prefix_tokens // PAGE
        tables = cache.plane_block_tables("revisit")
        groups = tuple(zip(*tables))[:n]
        admission.update(groups=groups, refs=[cache._refs[b] for group in groups for b in group])

    target = request(engine, "revisit", history + suffix, 16, on_first=inspect_live)
    final = drained(cache)
    hit = leading * PAGE
    expected_groups = [donor_groups[k] for k in list(cache._prefix_keys(history))[:leading]]
    checks = dict(
        six_complete_pages=before["entries"] == before["reachable"] == 6 and before["unknown"] == 0,
        inputs=len(history) == 97 and len(history + suffix) == 104,
        donor_and_pressure_cold=donor["hits"] == pressure["hits"] == 0,
        one_successful_claim=len(claims) == 1
        and claims[0]["success"]
        and claims[0]["requested"] == 24,
        released=len(freed) == len(set(freed)) == expected_evictions * DEPTHS
        and set(freed) == retired,
        surviving_donor_pages=after["chains"]["donor"]
        == dict(resident_positions=positions, reachable=leading),
        reachable=after["entries"] == 6 + survivors
        and after["reachable"] == 6 + leading
        and after["unknown"] == 0,
        live_refs=list(admission["groups"]) == expected_groups
        and admission["refs"] == [2] * (leading * DEPTHS),
        revisit_hits=target["hits"] == hit and target["spans"] == [(hit, 104 - hit)],
        drained=all(check_drained(d) for d in (donor_drain, pressure_drain, final)),
        complete_outputs=all(
            len(row["tokens"]) == n
            and row["exit_depths"] == [4] * n
            and row["finish_reason"] == "length"
            for row, n in ((donor, 65), (pressure, 1), (target, 16))
        ),
    )
    if target["fia_calls"] is not None:
        checks["revisit_fia"] = target["fia_calls"] == (cache.num_layers * DEPTHS if leading else 0)
    return dict(
        policy=policy,
        size=size,
        pool=cache.num_blocks,
        seed=SEED,
        prompt=prompt,
        pressure_input=cold,
        suffix=suffix,
        donor=donor,
        pressure=pressure,
        revisit=target,
        index_before=before,
        pressure_claims=claims,
        index_after=after,
        evicted_pages=len(evicted_keys),
        physically_reclaimed=len(freed),
        target_live_at_first_token=admission,
        drain_after_donor=donor_drain,
        drain_after_pressure=pressure_drain,
        drain_after_revisit=final,
        checks=checks,
        issues=[k for k, v in checks.items() if not v],
    )


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


@torch.inference_mode()
def worker(args):
    runtime = Path(kv_cache_manager.__file__).resolve().parents[2]
    if runtime != Path.cwd() or revision(runtime) != args.revision:
        raise RuntimeError(f"worker imported an unexpected checkout: {runtime}")
    npu = args.mode == "npu"
    if npu:
        import torch_npu
        from torch_npu.utils.collect_env import get_cann_version

        device = resolve_device("npu:0")
        torch.npu.set_device(device)
        torch.npu.matmul.allow_hf32 = False
        model = OuroForCausalLM.from_pretrained(
            args.checkpoint, device=device, dtype=torch.bfloat16
        ).eval()
        if model.config.num_hidden_layers != 24:
            raise ValueError("expected 24-layer Ouro-1.4B")
        info = dict(
            card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            chip=torch.npu.get_device_name(0),
            device=str(device),
            torch_npu=torch_npu.__version__,
            cann=str(get_cann_version()),
            hf32=False,
        )
    else:
        torch.manual_seed(SEED)
        model = OuroForCausalLM(
            OuroConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, vocab_size=128)
        ).eval()
        info = dict(device="cpu")
    engine = StageEngine(
        model,
        attention_backend="ascend_eager" if npu else "torch",
        cache_config=CacheConfig(
            block_size=PAGE, num_blocks=POOLS[args.size], enable_prefix_caching=True
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1, prefill_chunk_size=256, max_num_batched_tokens=256
        ),
        execution_config=ExecutionConfig(
            multi_stream=False, use_uva=False, packed_prefill=npu, ascend_paged_prefill=npu
        ),
    )
    try:
        if not npu:
            # Exercise the fixed-depth publication lifecycle on the CPU reference.
            engine._publish_generated_kv = True
        row = exercise(engine, args.arm, args.size)
        save(
            args.out,
            dict(
                **row,
                **info,
                revision=args.revision,
                pid=os.getpid(),
                torch=torch.__version__,
                dtype=str(next(model.parameters()).dtype),
            ),
        )
    finally:
        engine.close()


def compare(rows):
    a, b = rows["lru"], rows["leaf"]
    same_fixture = all(
        a[k] == b[k]
        for k in ("prompt", "suffix", "pressure_input", "pool", "seed", "size", "device", "dtype")
    )
    same_fixture &= a.get("card") == b.get("card")
    differences = {
        name: first_diff(a[name]["tokens"], b[name]["tokens"])
        for name in ("donor", "pressure", "revisit")
    }
    comparable = same_fixture and not differences["donor"] and not differences["pressure"]
    status = (
        "FAIL"
        if not same_fixture or a["issues"] or b["issues"]
        else "DIAGNOSTIC"
        if any(differences.values())
        else "PASS"
    )
    return dict(
        status=status,
        same_fixture=same_fixture,
        same_revisit_input=same_fixture and not differences["donor"],
        first_output_differences=differences,
        ttft_saved_ms=(a["revisit"]["ttft_ms"] - b["revisit"]["ttft_ms"] if comparable else None),
        ttft_saved_pct=100 * (1 - b["revisit"]["ttft_ms"] / a["revisit"]["ttft_ms"])
        if comparable
        else None,
        arms={
            k: dict(
                evicted_pages=r["evicted_pages"],
                physically_reclaimed=r["physically_reclaimed"],
                entries_after=r["index_after"]["entries"],
                reachable=r["index_after"]["reachable"],
                unreachable=r["index_after"]["unreachable"],
                donor_positions=r["index_after"]["chains"]["donor"]["resident_positions"],
                hits=r["revisit"]["hits"],
                prefill_rows=r["revisit"]["prefill_rows"],
                ttft_ms=r["revisit"]["ttft_ms"],
                issues=r["issues"],
            )
            for k, r in rows.items()
        },
    )


def launch(args):
    if args.baseline is None or (args.mode == "npu" and args.checkpoint is None):
        raise SystemExit("provide --baseline and, for NPU runs, --checkpoint")
    repos = {"leaf": ROOT, "lru": args.baseline.resolve()}
    revisions = {k: revision(r) for k, r in repos.items()}
    if revisions["lru"] != BASE or repos["lru"] == ROOT:
        raise SystemExit("the LRU control requires a separate checkout of e9a7e39")
    for repo in repos.values():
        subprocess.run(
            ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "vllm_rlt", "benchmarks"],
            check=True,
        )
    if args.mode == "cpu":
        plan = [(size, None, ("lru", "leaf")) for size in POOLS]
    else:
        cards = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1").split(",")
        if (
            len(cards) != 2
            or not all(c.isdecimal() for c in cards)
            or int(cards[0]) == int(cards[1])
        ):
            raise SystemExit(
                "specify two distinct physical cards, for example ASCEND_RT_VISIBLE_DEVICES=0,1"
            )
        plan = [("medium", cards[0], ("lru", "leaf")), ("medium", cards[1], ("leaf", "lru"))]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ckpt = args.checkpoint.resolve() if args.checkpoint else None
    save(
        out / "manifest.json",
        dict(
            revisions=revisions,
            upstream=UPSTREAM,
            mode=args.mode,
            seed=SEED,
            plan=plan,
            checkpoint=str(ckpt) if ckpt else None,
            weights=fingerprint(ckpt) if ckpt else None,
            page=PAGE,
            depths=DEPTHS,
            chunk=256,
            pools=POOLS,
            argv=sys.argv,
        ),
    )

    def run_pair(item):
        index, (size, card, order) = item
        folder = out / f"{index}-{size}"
        folder.mkdir()
        rows, errors = {}, []
        for arm in order:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                args.mode,
                "--arm",
                arm,
                "--size",
                size,
                "--revision",
                revisions[arm],
                "--out",
                str(folder / f"{arm}.json"),
            ]
            if ckpt:
                cmd.extend(["--checkpoint", str(ckpt)])
            env = dict(
                os.environ,
                PYTHONPATH=str(repos[arm]) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            )
            if card is not None:
                env["ASCEND_RT_VISIBLE_DEVICES"] = card
            with (folder / f"{arm}.log").open("w") as log:
                print(cmd, file=log, flush=True)
                try:
                    proc = subprocess.run(
                        cmd, cwd=repos[arm], env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                except OSError as exc:
                    errors.append(f"{arm}: {exc}")
                    print(exc, file=log)
                    continue
            if proc.returncode:
                errors.append(f"{arm} exit {proc.returncode}")
                continue
            try:
                row = json.loads((folder / f"{arm}.json").read_text())
                identity = (row["revision"], row["policy"], row["size"], row.get("card"))
                if identity != (revisions[arm], arm, size, card):
                    raise ValueError("worker identity differs from assignment")
                rows[arm] = row
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f"{arm}: {exc}")
        result = dict(round=index, size=size, card=card, order=order)
        if errors:
            return dict(**result, status="INCOMPLETE", errors=errors)
        return dict(**result, **compare(rows))

    with ThreadPoolExecutor(max_workers=2 if args.mode == "npu" else 1) as pool:
        pairs = list(pool.map(run_pair, enumerate(plan, 1)))
    repeat_differences = {}
    if args.mode == "npu" and not any(p["status"] == "INCOMPLETE" for p in pairs):
        for arm in ("lru", "leaf"):
            runs = [json.loads((out / f"{i}-medium" / f"{arm}.json").read_text()) for i in (1, 2)]
            for name in ("donor", "pressure", "revisit"):
                diff = first_diff(*(r[name]["tokens"] for r in runs))
                if diff:
                    repeat_differences[f"{arm}/{name}"] = diff
    states = [p["status"] for p in pairs]
    status = next((s for s in ("INCOMPLETE", "FAIL", "DIAGNOSTIC") if s in states), "PASS")
    if repeat_differences and status == "PASS":
        status = "DIAGNOSTIC"
    result = dict(status=status, pairs=pairs, repeat_differences=repeat_differences)
    if args.mode == "npu" and status == "PASS":
        result["paired_median_ttft_saved_ms"] = median(p["ttft_saved_ms"] for p in pairs)
        result["paired_median_ttft_saved_pct"] = median(p["ttft_saved_pct"] for p in pairs)
    save(out / "summary.json", result)
    print(status, out / "summary.json")
    return int(status != "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "npu"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--arm", choices=("lru", "leaf"), help=argparse.SUPPRESS)
    parser.add_argument("--size", choices=tuple(POOLS), help=argparse.SUPPRESS)
    parser.add_argument("--revision", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.arm:
        worker(args)
    else:
        raise SystemExit(launch(args))


if __name__ == "__main__":
    main()
