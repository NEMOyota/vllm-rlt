from itertools import combinations
from random import Random

import pytest

from vllm_rlt.worker.decode_buckets import plan_decode_buckets


def test_plan_is_optimal_and_preserves_capture_limits():
    rng = Random(32)
    for last in range(3, 11):
        for budget in range(2, last + 1):
            candidates = [(1, *middle, last) for middle in combinations(range(2, last), budget - 2)]
            for _ in range(6):
                weights = {k: rng.randint(0, 7) for k in range(1, last + 1)}
                old = rng.choice(candidates)
                result = plan_decode_buckets(old, weights)
                new = tuple(result["compilation_config"]["decode_cudagraph_capture_request_sizes"])

                def padding(sizes):
                    return sum(
                        (min(s for s in sizes if s >= k) - k) * n for k, n in weights.items()
                    )

                assert new in candidates
                assert padding(new) == min(map(padding, candidates)) == result["padding_after"]
                assert padding(old) == result["padding_before"]
                if padding(old) == padding(new):
                    assert old == new


@pytest.mark.parametrize(
    "sizes,counts",
    [
        ([], {}),
        ([1, 1], {}),
        ([4, 1], {}),
        ([1, 2], {0: 1}),
        ([1, 4], {5: 1}),
        ([1, 2], {1: -1}),
        ([1, 2], {True: 1}),
        ([1, 2], {1: 0.1}),
    ],
)
def test_invalid_decode_report(sizes, counts):
    with pytest.raises(ValueError):
        plan_decode_buckets(sizes, counts)


def test_no_replays_and_hits_below_minimum():
    assert plan_decode_buckets([1], {})["steps"] == 0
    report = plan_decode_buckets([4, 8, 16], {2: 3, 11: 20})
    assert report["padding_before"] == 106
    assert report["padding_after"] == 6
    assert report["compilation_config"]["decode_cudagraph_capture_request_sizes"] == [4, 11, 16]
