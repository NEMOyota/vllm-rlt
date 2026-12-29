"""Exercise the real V8 observation and host reduction without NPU dependencies."""

from collections import Counter
from enum import Enum
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_worker as worker
from experiments.glm54_w import measure, pw_mix, route_report


def test_v8_four_buckets_without_changing_the_scheduler_budget():
    assert ap.select("v8") == ["pw_mix"]
    assert ap.sessions("pw_mix") == {"resident": ap.PW_SCOPES}
    with pytest.raises(ValueError):
        ap.sessions("pw_mix", isolated=True)
    for arm in ("resident", *ap.PW_SCOPES):
        reference = ap.engine_options("piecewise", "wide")
        reference["additional_config"]["rlt_ascend_piecewise_sizes"] = [128, 256, 512, 1024]
        assert ap.engine_options("pw_mix", arm) == reference
    assert ap.PW_BUDGET == 2048
    assert ap.PW_CHUNK.width == ap.PW_LATE_CHUNK.width == 2816
    assert ap.PW_LATE_TAIL.width + ap.PW_LATE_TAIL.requests - 1 == ap.PW_BUDGET + 1
    assert ap.PW_TAIL.width == ap.PW_BUDGET + 1


def test_real_counters_do_not_charge_decode_or_padding_as_prompt_tokens():
    class Op(Enum):
        PRELUDE = "prelude"
        CORE = "core"
        CODA = "coda"

    counts, entries = Counter(), {}
    # A new one-token prompt and a cached one-token tail have the same length.
    # Only the latter can enter C. The original 2048-token chunk stays in A.
    for stage in measure.STAGES:
        depth = int(stage == "core1")
        op = Op(stage.rstrip("01"))
        d = NS(prefill=False, depth=depth, token_count=1, token_start=512)
        for start, n, width in ((0, 2048, 2048), (2048, 1, 128), (0, 1, None)):
            query = NS(prefill=True, depth=depth, token_start=start, token_count=n)
            spans = (d, query) if n == 1 else (query,)
            step = NS(
                op=op,
                prefill_bucket=None,
                num_tokens_after_padding=width,
                cudagraph_mode_override=NS(name="PIECEWISE" if width else "NONE"),
                cudagraph_manager=None,
            )
            worker._prefill_route(step, spans, counts, detail=True, mark_tails=True)
            if width:
                entries[op, depth, width] = NS(replays=1, live_rows=n + len(spans) - 1)
    manager = NS(stage_graphs={}, piecewise_graphs=entries, stage_replay_stats=lambda **k: [])
    counts.update(worker._graph_counts(manager, "pw_mix"))
    coverage = route_report._coverage(counts, [], 2, 2050)
    assert coverage["issues"] == []
    assert coverage["coverage"]["prelude"]["prefill_tokens"][:2] == [2049, 2050]
    assert pw_mix.added(counts, "mixed") == [0] * 4
    assert pw_mix.added(counts, "mixed_with_tails") == [1] * 4
    point = {"issues": []}
    pw_mix.describe(point, dict(counts=counts, waves=[{}]), "mixed_with_tails", coverage)
    assert point["pw_by_size"]["128"] == [[1] * 4, 1, 1, 126]
    assert point["pw_groups"]["mixed_first"] == [[0] * 4, [1] * 4]
    assert point["pw_groups"]["mixed_tail"] == [[1] * 4, [1] * 4]
    assert not point["issues"]
    counts["prefill/128xPW/live"] += 1
    assert "replay_mismatch" in route_report._coverage(counts, [], 2, 2050)["issues"]
