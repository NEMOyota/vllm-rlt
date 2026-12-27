"""Offline request adapter and a CPU oracle for GLM depth experiments."""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

from vllm_rlt.models.glm_loop.draft import Generate, Tokens, self_draft


class AsyncProbe:
    """Use one resident AsyncLLM, independent request IDs and private KV per call."""

    def __init__(self, engine: Any):
        self.engine = engine
        self._ids = itertools.count()

    async def sample(self, prefix: Tokens, depth: int, count: int, *, top_two: bool = False):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0,
            seed=0,
            max_tokens=count,
            ignore_eos=True,
            detokenize=False,
            logprobs=2 if top_two else None,
            output_kind=RequestOutputKind.FINAL_ONLY,
            extra_args={"rlt_target_loops": depth},
        )
        label = f"probe-{depth}-{next(self._ids)}"
        async for output in self.engine.generate(
            {"prompt_token_ids": list(prefix)}, params, request_id=label
        ):
            if output.finished:
                (choice,) = output.outputs
                if len(choice.token_ids) != count:
                    raise RuntimeError("Truncated GLM depth probe")
                return choice
        raise RuntimeError("GLM depth probe stream ended without a result")

    async def generate(self, prefix: Tokens, depth: int, count: int) -> Tokens:
        return tuple((await self.sample(prefix, depth, count)).token_ids)


async def measure_draft(generate: Generate, prompt: Tokens, count: int = 8, width: int = 2) -> dict:
    baseline = await generate(prompt, 2, count)
    result = await self_draft(generate, prompt, max_tokens=count, width=width)
    repeat = await generate(prompt, 2, count)

    def matches(other: Tokens):
        return sum(a == b for a, b in zip(baseline, other, strict=True))

    return {
        "tokens": count,
        "proposed": result.proposed,
        "accepted": result.accepted,
        "accepted_per_proposed": result.accepted / result.proposed,
        "blocks": result.blocks,
        "target_rows": result.target_rows,
        "matching_target": matches(result.tokens),
        "matching_target_repeat": matches(repeat),
    }


async def toy_generate(prefix: Tokens, depth: int, count: int) -> Tokens:
    """Deterministic test oracle with mismatches at some shallow positions."""
    history = list(prefix)
    for _ in range(count):
        drift = int(depth == 1 and len(history) % 5 == 2)
        history.append((history[-1] * 3 + len(history) + drift) % 97)
    return tuple(history[-count:])


if __name__ == "__main__":
    report = asyncio.run(measure_draft(toy_generate, (11, 5, 7), count=16, width=3))
    print(json.dumps({"scope": "synthetic", **report}))
