"""Decision-level tests for fresh-prefix, margin-gated depth routing."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from benchmarks.glm_dynamic_depth import RoutedProbe, ToyProbe, measure_route
from vllm_rlt.models.glm_loop.depth_router import Prediction, RoutePolicy, route_tokens


def test_rejection_drops_remaining_tokens_and_rebuilds_prefix():
    prompts = []

    async def predict(prefix, count):
        prompts.append(prefix)
        if len(prefix) == 1:
            return Prediction(10, 3.0), Prediction(99, 0.2), Prediction(98, 5.0)
        return (Prediction(7, 4.0),) * count

    deep = []

    async def generate(prefix, depth, count):
        assert depth == 2 and count == 1
        deep.append(prefix)
        return (20,)

    route = asyncio.run(
        route_tokens(predict, generate, (5,), max_tokens=6, policy=RoutePolicy(2, 3))
    )
    assert [r.token for r in route] == [10, 20, 7, 7, 7, 20]
    assert [r.depth for r in route] == [1, 2, 1, 1, 1, 2]
    assert [r.reason for r in route if r.depth == 2] == ["low_margin", "refresh"]
    assert prompts == [(5,), (5, 10, 20)]
    assert deep == [(5, 10), (5, 10, 20, 7, 7, 7)]


@pytest.mark.parametrize(
    "scores,gap",
    [
        ({1: 0.0, 2: -2.5}, 2.5),
        ({1: -2.0, 2: 0.0}, -2.0),
        ({1: -2.0, 2: -2.0}, 0.0),
        ({2: 0.0, 3: -1.0}, None),
        ({1: 0.0}, None),
        ({1: 0.0, 2: float("nan")}, None),
    ],
)
def test_selected_gap(scores, gap):
    assert Prediction.scored(1, scores) == Prediction(1, gap)


@pytest.mark.parametrize(
    "token,gap,reason",
    [
        (11, None, "missing_score"),
        (11, float("inf"), "missing_score"),
        (11, 0.0, "low_margin"),
        (10, 20.0, "check_eos"),
    ],
)
def test_deep_fallback_and_eos(token, gap, reason):
    async def predict(prefix, count):
        return (Prediction(token, gap),) * count

    async def deep(prefix, depth, count):
        return (10,)

    route = asyncio.run(
        route_tokens(
            predict, deep, (1,), max_tokens=3, policy=RoutePolicy(0.0, 3), eos=frozenset({10})
        )
    )
    assert len(route) == 1
    assert (route[0].token, route[0].reason, route[0].depth) == (10, reason, 2)


def test_all_deep_route_matches_reference():
    result = asyncio.run(measure_route(ToyProbe(), (1, 2), RoutePolicy(4.0, 4), 8))
    assert result["matching_target"] == result["matching_target_repeat"] == 8
    assert result["shallow_tokens"] == 0


def test_probe_top_two_from_async_outputs():
    class Engine:
        async def generate(self, inputs, params, request_id):
            assert params.logprobs == 2
            assert params.extra_args["rlt_target_loops"] == 1
            scores = {1: NS(logprob=-3.5), 5: NS(logprob=-0.5)}
            yield NS(finished=True, outputs=[NS(token_ids=[5, 3], logprobs=[scores, None])])

    result = asyncio.run(RoutedProbe(Engine()).predict((11, 12), 2))
    assert result == (Prediction(5, 3.0), Prediction(3, None))


@pytest.mark.parametrize("gap,limit", [(float("nan"), 1), (-0.3, 3), (1, 0), (2, True)])
def test_policy_input(gap, limit):
    with pytest.raises(ValueError):
        RoutePolicy(gap, limit)
