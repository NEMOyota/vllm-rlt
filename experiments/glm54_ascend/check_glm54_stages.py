"""Compare complete local rank traces. No tensors, prompts or generated text in summaries."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .native_smoke import CheckFailed
from .stage_probe import REGIONS
from .worker_probe import ANCHORS

FLOAT_KEYS = ("prelude", "core0_candidate", "core0", "core1_candidate", "core1", "coda")
LENGTHS = (127, 128, 129, 2047, 2048, 2049)


def errors(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    if reference.shape != actual.shape or reference.dtype != actual.dtype or not reference.numel():
        raise CheckFailed("tensor_contract")
    if not (torch.isfinite(reference).all() and torch.isfinite(actual).all()):
        raise CheckFailed("nonfinite")
    if torch.equal(reference, actual):
        return dict(rel_l2=0.0, max_abs=0.0, cos=1.0)
    a, b = reference.double().flatten(), actual.double().flatten()
    norm_a, norm_b = a.norm().item(), b.norm().item()
    if not norm_a or not norm_b:
        raise CheckFailed("unexpected_zero_norm")
    diff = a - b
    cos = a.dot(b).item() / (norm_a * norm_b)
    return dict(
        rel_l2=diff.norm().item() / norm_a,
        max_abs=diff.abs().max().item(),
        cos=min(1.0, max(-1.0, cos)),
    )


def worst(left: dict, right: dict) -> dict:
    if not left:
        return right
    return {k: (min if k == "cos" else max)(v, left[k]) for k, v in right.items()}


def tensors(trace: dict, length: int, poison: bool, budget: int) -> dict:
    """Reject missing events even if *both* sides of a comparison omitted them."""
    result = {}
    offset = 0
    chunks = trace["chunks"]
    for i, chunk in enumerate(chunks):
        n = chunk["rows"]
        if (
            not 0 < n <= budget
            or chunk["order"] != list(REGIONS.values())
            or chunk["reads"] != list(range(54, 82))
            or bool(chunk.get("poisoned")) != poison
            or set(chunk["topk"]) != set(ANCHORS)
            or not torch.equal(chunk["positions"], torch.arange(offset, offset + n))
        ):
            raise CheckFailed("invalid_stage_trace")
        for key in FLOAT_KEYS:
            if chunk[key].ndim != 2 or chunk[key].shape[0] != n:
                raise CheckFailed("invalid_hidden_rows")
            result[f"{i}.{key}"] = chunk[key]
        for anchor, buf in chunk["topk"].items():
            if buf.shape != (n, 2048) or buf.dtype != torch.int32:
                raise CheckFailed("invalid_topk_shape")
            result[f"{i}.anchor{anchor}"] = buf
        offset += n
    # Two generated tokens require a full prompt and one decode row.
    if (
        offset != length + 1
        or chunks[-1]["rows"] != 1
        or list(trace["logits"]) != [length - 1, length]
        or (length > budget and len(chunks) < 3)
    ):
        raise CheckFailed("incomplete_prompt_or_decode")
    for i, logit in trace["logits"].items():
        if logit.ndim != 2 or logit.shape[0] != 1 or logit.shape[1] <= 1:
            raise CheckFailed("invalid_logit_rows")
        result[f"{i}.logits"] = logit
    return result


def compare(reference: dict, actual: dict, envelope: dict | None, summary: dict) -> dict:
    """Freeze A/A limits independently for each length, rank, chunk and tensor."""
    if reference.keys() != actual.keys():
        raise CheckFailed("trace_event_mismatch")
    observations = {}
    for name, ref in reference.items():
        key = name.split(".")[1]
        value = actual[name]
        if key.startswith("anchor"):
            if ref.shape != value.shape:
                raise CheckFailed("topk_row_mismatch")
            count = (ref != value).sum().item()
            summary[key] = summary.get(key, 0) + count
            if count:
                row, col = (ref != value).nonzero()[0].tolist()
                raise CheckFailed(f"{name}_mismatch_{count}_first_{row}_{col}")
            continue
        metric = errors(ref, value)
        observations[name] = metric
        summary[key] = worst(summary.get(key, {}), metric)
        if envelope is not None and worst(envelope[name], metric) != envelope[name]:
            raise CheckFailed(f"{name}_outside_native_repeats")
    return observations


def compare_rank(root: Path, label: str, rank: int, n: int, budget: int, summary: dict):
    def load(tag):
        trace = torch.load(root / tag / f"{rank}.pt", map_location="cpu", weights_only=True)
        return tensors(trace, n, tag == "poison", budget)

    reference = load("native0")
    if label == "native0":
        # Check all finite values even before the first repeat arrives.
        compare(reference, reference, None, {})
        return
    limit_file = root / f"limits-{rank}.json"
    prior = {} if label == "native1" else json.loads(limit_file.read_text())
    repeat = label in ("native1", "native2")
    observed = compare(reference, load(label), None if repeat else prior, summary)
    if repeat:
        limit_file.write_text(
            json.dumps(
                {k: worst(prior.get(k, {}), v) for k, v in observed.items()}, allow_nan=False
            )
        )
