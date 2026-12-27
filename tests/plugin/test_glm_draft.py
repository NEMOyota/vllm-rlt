"""Exact greedy verification independent of NPU availability."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from benchmarks.glm_depth_probe import AsyncProbe, measure_draft, toy_generate
from vllm_rlt.models.glm_loop.draft import self_draft, verify_block


@pytest.mark.parametrize("width", [1, 2, 3, 8, 24])
@pytest.mark.parametrize("count", [1, 7, 20])
def test_verified_greedy_matches_target(width, count):
    report = asyncio.run(measure_draft(toy_generate, (5, 7), count=count, width=width))
    assert report["matching_target"] == report["matching_target_repeat"] == count
    assert report["target_rows"] >= count
    assert report["proposed"] >= report["accepted"]


def test_reject_invalid_suffix_and_commit_bonus():
    assert verify_block((2, 3, 4), (2, 9, 4, 8)).tokens == (2, 9)
    assert verify_block((2, 3, 4), (2, 3, 4, 8)).tokens == (2, 3, 4, 8)
    assert verify_block((2, 3, 4), (2, 3, 4)).tokens == (2, 3, 4)
    with pytest.raises(ValueError):
        verify_block((2, 3, 4), (2, 3))


def test_eos_in_accepted_block_and_rejected_suffix():
    async def fixed(prefix, depth, count):
        if depth == 1:
            return (7, 8, 9)[:count]
        return ((7, 8, 6, 4)[len(prefix) - 1],)

    r = asyncio.run(self_draft(fixed, (0,), max_tokens=5, width=3, eos=frozenset({8})))
    assert (r.tokens, r.accepted, r.blocks) == ((7, 8), 2, 1)
    r = asyncio.run(self_draft(fixed, (0,), max_tokens=3, width=3, eos=frozenset({9})))
    assert (r.tokens, r.accepted) == ((7, 8, 6), 2)


@pytest.mark.parametrize("bad_depth", [1, 2])
def test_incomplete_probes_rejected(bad_depth):
    async def fail(prefix, depth, count):
        return () if depth == bad_depth else (1,) * count

    with pytest.raises(ValueError, match="Incomplete"):
        asyncio.run(self_draft(fail, (1,), max_tokens=4, width=2))


def test_sampling_params_keep_loop_target_and_request_ids():
    calls = []

    class Engine:
        async def generate(self, inputs, params, request_id):
            calls.append(
                (request_id, params.extra_args["rlt_target_loops"], inputs["prompt_token_ids"])
            )
            assert params.temperature == 0 and params.ignore_eos
            yield NS(finished=True, outputs=[NS(token_ids=[3] * params.max_tokens)])

    report = asyncio.run(measure_draft(AsyncProbe(Engine()).generate, (11,), count=3, width=2))
    assert report["tokens"] == 3 and report["accepted"] == 2
    assert len({label for label, _, _ in calls}) == len(calls)
    assert [d for _, d, _ in calls] == [2, 1, 2, 2, 2, 2]
    assert [p for _, _, p in calls[2:5]] == [[11], [11, 3], [11, 3, 3]]
