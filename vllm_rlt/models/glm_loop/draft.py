"""Reference greedy self-drafting with isolated KV and a batched deep verifier.

This deliberately pays for fresh prefixes. It measures acceptance without
publishing draft KV, changing the scheduler's commit protocol or training a gate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

Tokens = tuple[int, ...]
Generate = Callable[[Tokens, int, int], Coroutine[Any, Any, Tokens]]


@dataclass(frozen=True, slots=True)
class Verification:
    tokens: Tokens
    accepted: int


def verify_block(draft: Tokens, target: Tokens) -> Verification:
    """Commit matching tokens, then one authoritative correction or bonus."""
    if not draft or len(target) not in (len(draft), len(draft) + 1):
        raise ValueError("Expected one target per draft position and an optional bonus")
    for i, candidate in enumerate(draft):
        if candidate != target[i]:
            # Later target rows conditioned on the rejected prefix are invalid.
            return Verification(target[: i + 1], i)
    return Verification(target, len(draft))


@dataclass(frozen=True, slots=True)
class DraftResult:
    tokens: Tokens
    proposed: int
    accepted: int
    blocks: int
    target_rows: int


async def self_draft(
    generate: Generate,
    prompt: Tokens,
    *,
    max_tokens: int,
    width: int,
    eos: frozenset[int] = frozenset(),
) -> DraftResult:
    """Call generate(prefix, depth, count) with greedy, exact-length sampling."""
    if not prompt or max_tokens < 1 or width < 1:
        raise ValueError("Need a non-empty prompt and positive generation budgets")
    emitted: Tokens = ()
    proposed = accepted = blocks = target_rows = 0
    while len(emitted) < max_tokens:
        prefix = prompt + emitted
        remaining = max_tokens - len(emitted)
        count = min(width, remaining)
        draft = await generate(prefix, 1, count)
        if len(draft) != count:
            raise ValueError("Incomplete shallow draft")
        # The scheduler does not expose prompt logprobs. Independently query
        # one full-depth token per proposed prefix, including a possible bonus.
        n = min(remaining, count + 1)
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(generate(prefix + draft[:i], 2, 1)) for i in range(n)]
        if any(len(t.result()) != 1 for t in tasks):
            raise ValueError("Incomplete target token")
        block = verify_block(draft, tuple(t.result()[0] for t in tasks))
        used = next(
            (i + 1 for i, token in enumerate(block.tokens) if token in eos), len(block.tokens)
        )
        emitted += block.tokens[:used]
        proposed += count
        accepted += min(block.accepted, used)
        target_rows += n
        blocks += 1
        if emitted[-1] in eos:
            break
    return DraftResult(emitted, proposed, accepted, blocks, target_rows)
