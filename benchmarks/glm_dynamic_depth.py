"""Compare a margin-based route with two full-depth greedy controls."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

from benchmarks.glm_depth_probe import AsyncProbe, toy_generate
from vllm_rlt.models.glm_loop.depth_router import Prediction, RoutePolicy, route_tokens
from vllm_rlt.models.glm_loop.draft import Tokens


class RoutedProbe(AsyncProbe):
    async def predict(self, prefix: Tokens, count: int) -> tuple[Prediction, ...]:
        choice = await self.sample(prefix, 1, count, top_two=True)
        scores = choice.logprobs if choice.logprobs is not None else [None] * count
        return tuple(
            Prediction.scored(token, {idx: row.logprob for idx, row in (table or {}).items()})
            for token, table in zip(choice.token_ids, scores, strict=True)
        )


async def measure_route(probe, prompt: Tokens, policy: RoutePolicy, count: int) -> dict:
    target = await probe.generate(prompt, 2, count)
    decisions = await route_tokens(
        probe.predict, probe.generate, prompt, max_tokens=count, policy=policy
    )
    repeat = await probe.generate(prompt, 2, count)

    def matches(other):
        return sum(a == b for a, b in zip(target, other, strict=True))

    return {
        "tokens": len(decisions),
        "min_gap": policy.min_gap,
        "max_shallow": policy.max_shallow,
        "reasons": dict(Counter(r.reason for r in decisions)),
        "shallow_tokens": sum(r.depth == 1 for r in decisions),
        "matching_target": matches(r.token for r in decisions),
        "matching_target_repeat": matches(repeat),
    }


class ToyProbe:
    generate = staticmethod(toy_generate)

    @staticmethod
    async def predict(prefix, count):
        ids = await toy_generate(prefix, 1, count)
        return tuple(
            Prediction(token, 0.1 if (len(prefix) + i) % 5 == 2 else 3.5)
            for i, token in enumerate(ids)
        )


if __name__ == "__main__":
    report = asyncio.run(measure_route(ToyProbe(), (11, 5, 7), RoutePolicy(1.0, 3), 16))
    print(json.dumps({"scope": "synthetic", **report}))
