"""Experimental token routing through the gated first Core or the full model.

Each shallow burst and each deep correction starts from the committed token
history in a fresh private request. A rejected suffix never becomes KV input.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from vllm_rlt.models.glm_loop.draft import Generate, Tokens


@dataclass(frozen=True, slots=True)
class Prediction:
    token: int
    gap: float | None

    @classmethod
    def scored(cls, token: int, logprobs: Mapping[int, float]) -> Prediction:
        """Return no confidence if top-2 evidence is missing or nonfinite."""
        if token not in logprobs or len(logprobs) < 2:
            return cls(token, None)
        if not all(math.isfinite(p) for p in logprobs.values()):
            return cls(token, None)
        other = max(value for key, value in logprobs.items() if key != token)
        gap = logprobs[token] - other
        return cls(token, gap if math.isfinite(gap) else None)


@dataclass(frozen=True, slots=True)
class RoutePolicy:
    min_gap: float
    max_shallow: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_gap) or self.min_gap < 0:
            raise ValueError("min_gap must be finite and nonnegative")
        if type(self.max_shallow) is not int or self.max_shallow < 1:
            raise ValueError("max_shallow must be a positive integer")


@dataclass(frozen=True, slots=True)
class Decision:
    token: int
    depth: int
    reason: str
    gap: float | None


Predict = Callable[[Tokens, int], Awaitable[tuple[Prediction, ...]]]


async def route_tokens(
    predict: Predict,
    generate: Generate,
    prompt: Tokens,
    *,
    max_tokens: int,
    policy: RoutePolicy,
    eos: frozenset[int] = frozenset(),
) -> tuple[Decision, ...]:
    """Emit high-margin candidates up to a forced refresh or a deep fallback."""
    if not prompt or max_tokens < 1:
        raise ValueError("Expected a prompt and positive generation budget")
    output: list[Decision] = []
    prefix = prompt
    while len(output) < max_tokens:
        count = min(policy.max_shallow, max_tokens - len(output))
        candidates = await predict(prefix, count)
        if len(candidates) != count:
            raise ValueError("Incomplete shallow prediction")
        reason = "refresh"
        gap = None
        for candidate in candidates:
            gap = candidate.gap
            if candidate.token in eos:
                reason = "check_eos"
                break
            if gap is None or not math.isfinite(gap):
                reason = "missing_score"
                gap = None
                break
            if gap <= 0 or gap < policy.min_gap:
                reason = "low_margin"
                break
            prefix += (candidate.token,)
            output.append(Decision(candidate.token, 1, "confident", gap))
        else:
            gap = None
        if len(output) == max_tokens:
            break
        # Already accepted shallow tokens change the next deep prompt. Never
        # carry later shallow logits past a correction, even if the IDs agree.
        deep = await generate(prefix, 2, 1)
        if len(deep) != 1:
            raise ValueError("Incomplete deep correction")
        output.append(Decision(deep[0], 2, reason, gap))
        if deep[0] in eos:
            break
        prefix += deep
    return tuple(output)
