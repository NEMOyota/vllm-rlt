"""CPU-only checks for per-group counters and the V4 host handoff."""

import asyncio
import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from experiments.glm54_w import ablate, host, measure, plan, route_report
from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import ablation_run as run
from experiments.glm54_w import ablation_worker as worker
from tests.test_glm54_v2 import FakeEngine


def layouts():
    return [list(r) if len(r) == 4 else [*r, None] for r in ap.phase3_layouts()]


def test_one_session_matches_optimized_inventory():
    assert ap.select("v4") == ["routes"]
    assert ap.sessions("routes") == {"active": ("active",)}
    assert ap.revision("routes", "active") == ap.PREFILL_PIN
    config = ap.engine_options("routes", "active")
    assert config == dict(
        ap.phase3_options(), worker_extension_cls="experiments.glm54_w.v3_memory.MemoryWorker"
    )
    assert ap.cases("routes", "active") == (
        "Overlap-C5-N5",
        "W2-C32-N64",
        "W5-C8-N32",
        "W6-C8-N64",
        "W7-C32-N64",
    )


def test_runner_probe_counts_successes_once_and_preserves_engine_errors(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm_rlt.worker.input_batch",
        NS(_direct_group_ineligibility_reason=lambda step: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_rlt.core.loop_types",
        NS(LoopLayout=NS(from_model_config=lambda _: NS(prefer_running_core=True))),
    )
    manager = NS(
        stage_graphs={},
        prefill_buckets=(),
        stage_replay_stats=lambda **_: [],
        prefill_plan=NS(resolve=lambda *_: (None, "row_split")),
        prefill_page_sizes=(128,),
    )
    sentinel = object()

    def execute(step, *, fail=False):
        if fail:
            raise RuntimeError("engine")
        step.ordered_spans = step.spans
        return sentinel

    w = worker.AblationWorker()
    w.rank = 0
    w.model_runner = runner = NS(
        _loop_cudagraph_manager=manager,
        _execute_loop_group=execute,
        _loop_input_builder=NS(tp_graph_padding=True),
        model_config=None,
        vllm_config=NS(scheduler_config=NS(policy="fcfs")),
    )
    for _ in range(2):
        assert w.w_observe("routes", False)["counts"] == {}
    step = NS(
        is_uniform_decode=False,
        op=NS(value="prelude"),
        prefill_bucket=None,
        cudagraph_manager=manager,
        spans=[NS(prefill=True, token_count=128, token_start=0)] * 3,
    )
    assert runner._execute_loop_group(step) is sentinel
    step.is_uniform_decode = True
    assert runner._execute_loop_group(step) is sentinel
    with pytest.raises(RuntimeError, match="engine"):
        runner._execute_loop_group(step, fail=True)
    step.is_uniform_decode = False
    step.spans = [NS()]
    assert runner._execute_loop_group(step) is sentinel
    counts = w.w_observe("routes", False)["counts"]
    assert counts["shape/prelude/row_split/0/128,128,128/3/-"] == 1
    assert counts["route_gap"] == 1 and counts["requests/batch/eager"] == 3


def test_coverage_counts_only_prompt_tokens_and_matched_replays():
    counts = Counter()
    for stage in measure.STAGES:
        counts[f"shape/{stage}/row_split/0/128,128,128/3/-"] = 1
        counts[f"shape/{stage}/row_split/0/1024,1024/2/-"] = 1
        counts[f"shape/{stage}/padded/4/127/1/132x5d4"] = 1
        counts[f"shape/{stage}/continuation/0/16/0/-"] = 1
        counts[f"prefill/132x5d4/{stage}"] = 1
    counts["prefill/132x5d4/live"] = 131
    counts["prefill/132x5d4/padding"] = 1
    tokens = 384 + 2048 + 127 + 16
    result = route_report._coverage(counts, layouts(), 6, tokens)
    assert result["issues"] == []
    assert result["row_padding_upper_bound"] == {"512x4d0": [1] * 4, "no_fit": [1] * 4}
    for stage in measure.STAGES:
        row = result["coverage"][stage]
        assert row["groups"] == [1, 4, 25.0] and row["pad_tokens"] == 1
        assert row["new_requests"] == [1, 6, 16.67]
        assert row["prefill_tokens"][:2] == [127, tokens]
    counts["prefill/132x5d4/core0"] = 2
    result = route_report._coverage(counts, layouts(), 6, tokens)
    assert result == {"issues": ["replay_mismatch"]}
    assert "coverage" not in route_report._coverage({}, layouts(), 1, 128)


class RouteEngine(FakeEngine):
    """A known all-graph stream with an optional missing rank sample for W2."""

    def __init__(self, folder, gap):
        super().__init__("routes", folder)
        self.arm = "active"
        self.gap = gap

    async def collective_rpc(self, method, args):
        rows = await super().collective_rpc(method, args)
        for row in rows:
            row.update(layouts=layouts(), policy={"policy": "fcfs", "prefer_running_core": True})
        if self.gap and (self.folder / (ap.W2 + "-wave1.json")).exists():
            rows[-1]["counts"]["route_gap"] = 1
            self.gap = False
        return rows

    def group(self, width, prompts=1, decode=0):
        size = prompts * width + decode
        self.hit((size, prompts + decode, decode), size)
        q = ",".join([str(width)] * prompts)
        layout = f"{size}x{prompts + decode}d{decode}"
        for s in measure.STAGES:
            self.counts[f"shape/{s}/exact/{decode}/{q}/{prompts}/{layout}"] += 1

    async def add_request(self, request_id, prompt, params, data_parallel_rank):
        stream = await super().add_request(request_id, prompt, params, data_parallel_rank)
        if request_id.endswith("-0"):
            self.group(128, 4)
        return stream

    async def generate(self, prompt, params, request_id, data_parallel_rank):
        self.group(len(prompt["prompt_token_ids"]), decode=4 if "Overlap" in request_id else 0)
        async for output in super().generate(prompt, params, request_id, data_parallel_rank):
            yield output


@pytest.mark.parametrize("gap", [False, True])
def test_five_point_report_excludes_warmups_and_survives_rank_gap(monkeypatch, tmp_path, gap):
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=NS))
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", NS(RequestOutputKind=NS(DELTA="delta"))
    )

    async def inventory(*args, **kwargs):
        return dict(sizes=plan.SIZES, utilization=0.96, kv_blocks=1039), [59000] * 8

    monkeypatch.setattr(measure, "inventory", inventory)
    dest = tmp_path / "routes"
    folder = dest / "active/run/rlt_tp8"
    folder.mkdir(parents=True)
    prompts = {n: [[i] * n for i in range(64)] for n in (128, 1024)}
    prompts[None] = prompts[128]
    engine = RouteEngine(folder, gap)
    spec = dict(topic="routes", arm="active", waves=1, sha=ap.PREFILL_PIN)
    job = dict(
        **spec, engine_loads=1, status="COLLECTED", warnings=[], cases={}, release="PASS", exit=0
    )
    asyncio.run(
        asyncio.wait_for(run.suite(engine, folder, spec, prompts, job, lambda _: None), timeout=20)
    )
    ablate.save(dest, {"active": job})
    raw = (dest / "feedback.json").read_bytes()
    assert len(raw) < host.FEEDBACK_LIMIT
    assert b"prompt_token_ids" not in raw and b"shape/" not in raw
    summary = json.loads(raw)
    assert summary["status"] == ("REVIEW" if gap else "COLLECTED")
    cases = summary["cases"]
    assert len(cases) == 5 and cases[ap.W2]["metrics"]["tok_s"] > 0
    if gap:
        assert "coverage" not in cases[ap.W2]
    else:
        assert cases[ap.W2]["coverage"]["core0"]["groups"] == [64, 64, 100.0]
    assert cases["Overlap-C5-N5"]["coverage"]["prelude"]["new_requests"] == [5, 5, 100.0]
    assert cases[ap.W7]["coverage"]["coda"]["groups"] == [64, 64, 100.0]
    assert ablate.rebuild(tmp_path, ["routes"], tmp_path / "rebuilt") == (2 if gap else 0)
    assert (tmp_path / "rebuilt/routes/feedback.json").read_bytes() == raw
