"""Portable workload definitions, input provenance and client-side latency metrics."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

CORPUS_SHA = "75c3b3c80cc9d37e550ffc7f0efe183f6c07a43128fb5a08b9a57889fb79667f"
WARMUP = 8


@dataclass(frozen=True)
class Case:
    name: str
    concurrency: int
    requests: int
    width: int | None
    cap: int = 128

    @property
    def key(self):
        return f"{self.name}-C{self.concurrency}-N{self.requests}"


CASES = (
    Case("W1", 1, 8, 128),
    Case("W2", 32, 64, 128),
    Case("W3", 16, 32, 4096),
    Case("W4", 32, 64, 4096),
    Case("Long", 64, 128, 4096),
    Case("W7", 32, 64, None, 512),
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def corpus_ready(path):
    try:
        return bool(path) and hashlib.sha256(Path(path).read_bytes()).hexdigest() == CORPUS_SHA
    except OSError:
        return False


def encode(tokenizer, text):
    raw = tokenizer.encode(text, add_special_tokens=False)
    return list(getattr(raw, "ids", raw))


def repeat(tokens, width):
    return (tokens * (1 + width // len(tokens)))[:width]


def prepare(tokenizer, path, max_len):
    """Match the W harness for real data. Synthetic rows are never labeled ShareGPT."""
    if path:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != CORPUS_SHA:
            raise ValueError("corpus changed after handshake")
        texts = [
            next(t["value"] for t in row["conversations"] if t["from"] == "human")
            for row in json.loads(raw)
        ]
    else:
        texts = [f"Question {i}. Explain why ice floats on water. " for i in range(256)]
    natural = [encode(tokenizer, t) for t in texts]
    if len(natural) != 256 or not all(natural):
        raise ValueError("invalid corpus")
    stream = [i for row in natural for i in row]
    prompts = {}
    for case in CASES:
        if case.width is None:
            if path and max(map(len, natural)) + case.cap <= max_len:
                prompts[case.key] = natural[: case.requests]
        else:
            if case.width + case.cap > max_len:
                raise ValueError("fixed workload exceeds context")
            offset = 0
            data = repeat(stream, len(stream) + case.width)
            fixed = prompts[case.key] = []
            for row in natural[: case.requests]:
                fixed.append(data[offset : offset + case.width])
                offset += len(row)
    return prompts


def partition(case, count, node=None):
    """node=None means one request dispatcher, even with many underlying DP cores."""
    if node is None or case.concurrency == 1:
        return (range(count) if node != 1 else range(0)), case.concurrency
    return range(node, count, 2), (case.concurrency + 1 - node) // 2


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    i = (len(sorted_values) - 1) * p / 100
    lo = int(i)
    return round(
        sorted_values[lo]
        + (i - lo) * (sorted_values[min(lo + 1, len(sorted_values) - 1)] - sorted_values[lo]),
        3,
    )


def summary(records, seconds):
    """Pool individual observations from both replicas before computing percentiles."""

    def dist(key):
        values = sorted(r[key] for r in records if r[key] is not None)
        return [percentile(values, p) for p in (50, 95)]

    gaps = sorted(v for r in records for v in r["gaps"])
    tokens = sum(r["tokens"] for r in records)
    return dict(
        requests=len(records),
        tokens=tokens,
        wall_s=round(seconds, 4),
        tok_s=round(tokens / seconds, 4) if seconds > 0 else None,
        ttft=dist("ttft"),
        tpot=dist("tpot"),
        e2e=dist("e2e"),
        itl=[percentile(gaps, p) for p in (50, 95, 99, 100)],
        gaps_gt_1s=sum(g > 1000 for g in gaps),
        intervals=len(gaps),
        coalesced=sum(r["coalesced"] for r in records),
        preemptions=sum(r["preemptions"] for r in records)
        if records and all(r["preemptions"] is not None for r in records)
        else None,
        routes=dict(Counter(str(r["dp"]) for r in records)),
        finishes=dict(Counter(r["finish"] for r in records)),
    )


def sampling(limit, fixed=True):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    return SamplingParams(
        temperature=0,
        seed=0,
        max_tokens=limit,
        ignore_eos=fixed,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
    )


async def stream(engine, routes, label, ids, params, *, dp=None, signal=None, cancel=False):
    """Measure DELTA arrivals. A coalesced chunk does not imply zero inter-token times."""
    output, gaps = [], []
    first = last = None
    coalesced = 0
    finish = None
    metrics = None
    bad_id = False
    start = time.perf_counter()
    response = engine.generate(
        {"prompt_token_ids": ids}, params, request_id=label, data_parallel_rank=dp
    )
    try:
        async for event in response:
            now = time.perf_counter()
            bad_id |= event.request_id != label
            if event.outputs:
                choice = event.outputs[0]
                if choice.token_ids:
                    if first is None:
                        first = now
                    else:
                        gaps.append((now - last) * 1000)
                    last = now
                    output.extend(choice.token_ids)
                    coalesced += len(choice.token_ids) - 1
                    if signal is not None and len(output) >= 4 and not signal.is_set():
                        signal.set()
                    if cancel and not event.finished:
                        await engine.abort(label)
                        finish = "cancelled"
                        break
                if event.finished:
                    finish = choice.finish_reason
                    metrics = getattr(event, "metrics", None)
    finally:
        if signal is not None:
            signal.set()
        await response.aclose()
    end = time.perf_counter()
    ok = (
        bool(output)
        and not bad_id
        and (
            finish == "cancelled"
            if cancel
            else (
                finish in ("length", "stop")
                and len(output) <= params.max_tokens
                and (not params.ignore_eos or len(output) == params.max_tokens)
            )
        )
    )
    return dict(
        id=label,
        dp=routes.get(label),
        requested_dp=dp,
        ok=ok,
        finish=finish or "missing",
        tokens=len(output),
        ids=output,
        gaps=gaps,
        coalesced=coalesced,
        start=start,
        end=end,
        first=first,
        last=last,
        ttft=(first - start) * 1000 if first is not None else None,
        tpot=(last - first) * 1000 / (len(output) - 1) if gaps else None,
        e2e=(end - start) * 1000,
        preemptions=getattr(metrics, "num_preemptions", None),
    )


async def wave(engine, routes, case, prompts, label, node=None):
    indices, capacity = partition(case, len(prompts), node)
    slots = asyncio.Semaphore(capacity)
    params = sampling(case.cap, case.width is not None)

    async def submit(i):
        async with slots:
            result = await stream(engine, routes, f"{label}-{i}", prompts[i], params)
            return dict(result, index=i)

    return await asyncio.gather(*(submit(i) for i in indices))
