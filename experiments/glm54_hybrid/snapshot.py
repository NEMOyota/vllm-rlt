"""Hybrid C, native N, or independent B. One model initialization per host and arm."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from .engine import CHUNK, DP, STAGES, options, serve_peer
from .node import HCCL, save
from .observe import check_tail, observe, replay, rpc, validate
from .workload import (
    CASES,
    WARMUP,
    digest,
    encode,
    prepare,
    repeat,
    sampling,
    stream,
    summary,
    wave,
)


class Peers:
    """Only independent servers need application-level synchronization.

    Common wall time is measured on node zero from the release signal to both
    completions. Do not include JSON transfer, percentile reduction or worker RPCs.
    """

    def __init__(self, node=None, store=None):
        self.node, self.store = node, store

    def exchange(self, key, payload):
        if self.store is None:
            return [payload]
        self.store.set(f"{key}/{self.node}", json.dumps(payload, separators=(",", ":")))
        return [json.loads(self.store.get(f"{key}/{i}")) for i in range(DP)]

    def start(self, key):
        if self.store is None:
            return time.perf_counter()
        if self.node == 1:
            self.store.set(f"{key}/ready", "1")
            self.store.get(f"{key}/go")
            return None
        self.store.get(f"{key}/ready")
        start = time.perf_counter()
        self.store.set(f"{key}/go", "1")
        return start

    def end(self, key, start):
        if self.store is None:
            return time.perf_counter() - start
        if self.node == 1:
            self.store.set(f"{key}/done", "1")
            return float(self.store.get(f"{key}/seconds"))
        self.store.get(f"{key}/done")
        elapsed = time.perf_counter() - start
        self.store.set(f"{key}/seconds", str(elapsed))
        return elapsed


@contextmanager
def routing(core, node):
    """Pass through vLLM's choice without replacing its load-balancing algorithm."""
    if node is not None:

        class Local(dict):
            def get(self, label):
                return node

        yield Local()
        return
    chosen = {}
    decide = getattr(core, "get_core_engine_for_request", None)
    if decide is None:
        yield chosen
        return

    def route(request):
        target = decide(request)
        chosen[request.external_req_id] = core.core_engines.index(target)
        return target

    with patch.object(core, "get_core_engine_for_request", route):
        yield chosen


def stat_logger(samples):
    from vllm.v1.metrics.loggers import StatLoggerBase

    class Peaks(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            self.index = engine_index

        def record(
            self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0, **kwargs
        ):
            s = scheduler_stats
            if s is None:
                return
            row = samples.setdefault(self.index, dict(running=0, waiting=0, kv=0, preemptions=0))
            row["running"] = max(row["running"], s.num_running_reqs)
            row["waiting"] = max(
                row["waiting"], s.num_waiting_reqs + getattr(s, "num_skipped_waiting_reqs", 0)
            )
            row["kv"] = max(row["kv"], round(s.kv_cache_usage, 5))
            row["preemptions"] += getattr(s, "num_preempted_reqs", 0)

        def log_engine_initialized(self):
            pass

    return Peaks


def inventory(rows):
    keys = (
        "topology",
        "worker",
        "runner",
        "backbone",
        "state",
        "proxy",
        "sizes",
        "mode",
        "graphs",
        "prefill_graphs",
        "async_scheduling",
        "max_len",
        "max_seqs",
        "chunk",
        "kv_dtype",
        "automatic",
        "utilization",
    )
    return dict(
        ranks=len(rows),
        **{k: rows[0][k] for k in keys},
        kv_blocks=[r["kv_blocks"] for r in rows],
        kv_tokens=[r["kv_tokens"] for r in rows],
    )


def compact(records):
    """Only the experiment's short synthetic vectors, never corpus text."""
    return {r["id"]: dict(dp=r["dp"], ok=r["ok"], ids=r["ids"]) for r in records}


async def functional(engine, routes, seed, arm):
    """Run named synthetic controls before the warmups. Never fail on greedy drift."""
    evidence = {}
    issues = []
    local = arm == "B"

    async def one(name, n, dp=None, budget=6, cancel=False):
        r = await stream(
            engine,
            routes,
            name,
            repeat(seed, n),
            sampling(budget),
            dp=None if local else dp,
            cancel=cancel,
        )
        if not r["ok"] or (not local and (r["dp"] is None or (dp is not None and dp != r["dp"]))):
            issues.append(name)
        return r

    if arm == "C":

        async def tail():
            rows = await asyncio.gather(one("short", 25, 0, 8), one("tail", CHUNK + 1, 1, 5))
            evidence.update(compact(rows))

        observed = check_tail(await observe(engine, "tail", tail), CHUNK)
        issues.extend(observed["issues"])
    else:
        observed = None
    for i in (0, 1):
        for n in (128, CHUNK):
            # Unequal prompt and output lengths force different row lifetimes.
            rows = await asyncio.gather(
                *(one(f"boundary-{n + off}-{i}", n + off, budget=6 + off) for off in (-1, 0, 1))
            )
            evidence.update(compact(rows))
        records = await asyncio.gather(*(one(f"balanced-{r}-{i}", 128, r) for r in range(DP)))
        evidence.update(compact(records))
        evidence.update(compact([await one(f"solo-{i}", 25, i)]))
    for label, cancel in (("abort", True), ("reuse", False)):
        evidence.update(compact([await one(label, 129, 0, 64 if cancel else 6, cancel)]))
    auto = await asyncio.gather(
        *(one(f"automatic-{i}", n) for i, n in enumerate((25, 2049, 128, 127, 128, 129, 25, 128)))
    )
    evidence.update(compact(auto))
    split = Counter(str(r["dp"]) for r in auto)
    if not local and set(split) != {"0", "1"}:
        issues.append("automatic_split_unverified")
    drift = [
        n
        for n in evidence
        if n.startswith(("balanced-", "boundary-", "solo-"))
        and n.endswith("-0")
        and n[:-1] + "1" in evidence
        and evidence[n]["ids"] != evidence[n[:-1] + "1"]["ids"]
    ]
    after = await rpc(engine, "p18_inventory")
    states = [r["states"] for r in after]
    if any(states):
        issues.append("residual_states")
    return dict(
        tail=observed,
        requests=evidence,
        issues=issues,
        auto=split,
        states_after=states,
        repeat_drift=drift,
    )


async def stagger(engine, routes, seed, dp, scenario, label):
    event = asyncio.Event()

    async def long():
        await event.wait()
        target = {"other": 1 - dp, "same": dp, "auto": None}[scenario]
        return await stream(
            engine, routes, label + "-long", repeat(seed, CHUNK + 1), sampling(5), dp=target
        )

    tasks = [
        stream(
            engine,
            routes,
            label + "-short",
            repeat(seed, 25),
            sampling(24),
            dp=dp if scenario != "auto" else None,
            signal=event,
        )
    ]
    if scenario != "solo":
        tasks.append(long())
    return await asyncio.gather(*tasks)


async def interference(engine, routes, seed):
    results = {}
    for dp, kind in [(d, k) for d in range(DP) for k in ("solo", "same", "other")] + [(0, "auto")]:
        key = f"{dp}-{kind}"
        save("progress.json", dict(phase="interference", case=key))
        before = await rpc(engine, "p18_inventory")
        rows = await stagger(engine, routes, seed, dp, kind, key)
        after = await rpc(engine, "p18_inventory")
        graphs, issues = replay(before, after)
        save(f"mixed-{key}.json", rows)
        short = rows[0]
        overlap = bool(len(rows) > 1 and short["last"] and rows[1]["start"] < short["last"])
        if kind != "solo" and not overlap:
            issues.append("overlap_not_observed")
        if not all(
            r["ok"]
            and r["dp"] is not None
            and (r["requested_dp"] is None or r["requested_dp"] == r["dp"])
            for r in rows
        ):
            issues.append("request_or_route")
        results[key] = dict(
            dp=[r["dp"] for r in rows],
            overlap=overlap,
            itl=summary([short], 1)["itl"],
            gaps=[round(g, 2) for g in short["gaps"]],
            live_prelude=sum(g[0][2] for g in graphs) if graphs else None,
            expected_decode=sum(max(0, r["tokens"] - 1) for r in rows),
            issues=issues,
        )
    return results


def combine(case, prompts, parts, seconds):
    rows = sorted((r for part in parts for r in part["records"]), key=lambda r: r["index"])
    issues = [e for part in parts for e in part["issues"]]
    if [r["index"] for r in rows] != list(range(case.requests)) or len(
        {r["id"] for r in rows}
    ) != case.requests:
        issues.append("missing_or_duplicate")
    if any(not r["ok"] for r in rows):
        issues.append("invalid_output")
    if any(r["dp"] is None for r in rows):
        issues.append("unobserved_routing")
    graphs = [lane for part in parts for lane in part["graphs"]]
    if any(part["states"] for part in parts):
        issues.append("residual_states")
    metrics = summary(rows, seconds)
    expected = sum(max(0, r["tokens"] - 1) for r in rows)
    replayed = sum(lane[0][2] for lane in graphs) if graphs else None
    return dict(
        **metrics,
        issues=issues,
        inputs=digest([case.key, case.cap, case.width is not None, prompts]),
        input_tokens=sum(map(len, prompts)),
        lengths=digest([r["tokens"] for r in rows]),
        outputs=digest([r["ids"] for r in rows]),
        graphs=graphs or None,
        expected_decode=expected,
        live_prelude=replayed,
        decode_gap=expected - replayed if graphs else None,
        residual_states=[part["states"] for part in parts],
        peaks=[part["stats"] for part in parts],
    )


async def run_case(engine, routes, stats, peers, case, prompts):
    key = case.key
    save("progress.json", dict(phase="warmup", case=key))
    warm = await wave(engine, routes, case, prompts[:WARMUP], "warm-" + key, peers.node)
    before = await rpc(engine, "p18_inventory")
    save("progress.json", dict(phase="measure", case=key))
    stats.clear()
    started = peers.start(key)
    records = await wave(engine, routes, case, prompts, key, peers.node)
    seconds = peers.end(key, started)
    peaks = dict(stats)
    after = await rpc(engine, "p18_inventory")
    graphs, issues = replay(before, after)
    if any(not r["ok"] for r in warm):
        issues.append("warmup_output")
    local = dict(
        records=records,
        graphs=graphs,
        issues=issues,
        stats=peaks,
        states=after[0]["states"]
        if after[0]["states"] is None
        else max(r["states"] for r in after),
    )
    save(f"{key}.json", dict(**local, before=before, after=after, warmup=warm, seconds=seconds))
    parts = peers.exchange("results/" + key, local)
    try:
        result = combine(case, prompts, parts, seconds)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        # Both engines drained, both ledgers persisted. Keep independent cases.
        result = dict(issues=["summary_" + type(exc).__name__])
    return result, after


async def profiles(engine, routes, seed):
    from .traces import summarize_window

    result = {}
    for kind in ("decode", "overlap", "experts"):
        save("progress.json", dict(phase="profile", window=kind))

        async def task(kind=kind):
            if kind == "overlap":
                return await stagger(engine, routes, seed, 0, "other", "trace")
            length = 128 if kind == "experts" else 25
            count = 1 if kind == "experts" else 6
            return await asyncio.gather(
                *(
                    stream(
                        engine, routes, f"{kind}-{dp}", repeat(seed, length), sampling(count), dp=dp
                    )
                    for dp in range(DP)
                )
            )

        rows = await observe(engine, kind, task)
        try:
            result[kind] = summarize_window(kind, rows)
        except Exception as exc:
            result[kind] = dict(status="REVIEW", reason=type(exc).__name__)
        save("capture.json", result)
    return result


async def measure(config, head, node, arm):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    stats = {}
    identity = json.loads(Path("identity.json").read_text())
    for key in ("arm", "profile", "mode"):
        identity.pop(key, None)
    report = dict(
        arm=arm,
        status="INCOMPLETE",
        waves=1,
        warmup=WARMUP,
        revision=os.environ["PR3_SHA"],
        schema=1,
        profile="NOT_RUN",
        cases={},
        graph_fields=["replays", "dummy", "live", "pad"],
        stages=STAGES,
        manifest=digest(identity),
    )
    save("feedback.json", report)
    save("progress.json", dict(phase="load"))
    started = time.perf_counter()
    peers = Peers()
    if arm == "B":
        from torch.distributed import TCPStore

        peers = Peers(node, TCPStore(head, HCCL, DP, node == 0, timeout=timedelta(minutes=30)))
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**config), stat_loggers=[stat_logger(stats)])
    try:
        save("progress.json", dict(phase="inventory"))
        rows = await rpc(engine, "p18_inventory")
        save("inventory.json", rows)
        gaps = validate(rows, arm, node, config)
        tokenizer = engine.get_tokenizer()
        seed = encode(tokenizer, "Explain why ice floats on water. ")
        path = os.getenv("P18_CORPUS")
        prompts = prepare(tokenizer, path, config["max_model_len"])
        report.update(
            load_s=round(time.perf_counter() - started, 2),
            input_kind="sharegpt" if path else "synthetic_fixed",
            inventory=peers.exchange("inventory", inventory(rows)),
            runtime_gaps=sorted({g for part in peers.exchange("gaps", gaps) for g in part}),
        )
        if len(set(peers.exchange("manifest", digest(prompts)))) != 1:
            raise RuntimeError("B prompt schedule mismatch")
        save("feedback.json", report)
        with routing(engine.engine_core, peers.node) as routes:
            save("progress.json", dict(phase="functional"))
            checks = await functional(engine, routes, seed, arm)
            report["functional"] = peers.exchange("functional", checks)
            save("feedback.json", report)
            if arm != "B":
                report["interference"] = await interference(engine, routes, seed)
                save("feedback.json", report)
            for case in CASES:
                if case.key not in prompts:
                    report["cases"][case.key] = dict(
                        status="SKIPPED", reason="no_shared_corpus" if not path else "context"
                    )
                    continue
                print("BEGIN", case.key, flush=True)
                row, rows = await run_case(engine, routes, stats, peers, case, prompts[case.key])
                row["status"] = "REVIEW" if row["issues"] else "COLLECTED"
                report["cases"][case.key] = row
                save("feedback.json", report)
                print("END", case.key, row["status"], row.get("tok_s"), flush=True)
            report["peak_reserved_mib"] = peers.exchange(
                "reserved", max(r.get("reserved_mib", 0) for r in rows)
            )
            report["peak_mib"] = peers.exchange("peak", max(r["peak_mib"] for r in rows))
            report["measurements"] = (
                "REVIEW"
                if any(c["status"] == "REVIEW" for c in report["cases"].values())
                else "COLLECTED"
            )
            report["checks"] = (
                "REVIEW"
                if report["runtime_gaps"]
                or any(f["issues"] for f in report["functional"])
                or any(c["issues"] for c in report.get("interference", {}).values())
                else "OBSERVED"
            )
            report["status"] = report["measurements"]
            save("feedback.json", report)
            if os.environ["P18_PROFILE"] == "1":
                captures = await profiles(engine, routes, seed)
                report["capture"] = captures
                report["profile"] = (
                    "CAPTURED"
                    if all(r["status"] == "CAPTURED" for r in captures.values())
                    else "REVIEW"
                )
    finally:
        save("feedback.json", report)
        save("progress.json", dict(phase="shutdown"))
        engine.shutdown()
        save("progress.json", dict(phase="closed"))


def main(head, node):
    arm = os.environ["P18_ARM"]
    os.environ["PR3_NODE"] = str(node)
    config = options(head, node, arm=arm)
    config["worker_extension_cls"] = "experiments.glm54_hybrid.observe.Worker"
    if node and arm != "B":
        serve_peer(config, node)
    else:
        asyncio.run(measure(config, head, node, arm))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
