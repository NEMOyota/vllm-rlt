"""Exercise the disposable TP8 benchmark using the real worker counter RPC."""

import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from experiments.glm54_ascend import decode_graph, m1, m1_job, prefill_graph
from experiments.glm54_ascend.native_smoke import CheckFailed
from experiments.glm54_ascend.stage_probe import REGIONS, WorkerProbe
from vllm_rlt.core.loop_types import LoopOp


class Engine:
    def __init__(self):
        self.llm_engine = NS(
            model_config=NS(max_model_len=4096),
            engine_core=NS(engine_core=NS(scheduler=NS(get_kv_cache_usage=lambda: 0))),
        )
        self.workers = []
        for rank in range(8):
            worker = WorkerProbe()
            worker.rank = rank
            manager = NS(
                mode=NS(name="FULL_DECODE_ONLY"),
                full_decode_sizes=(1, 2, 4),
                exact_prefill_sizes=(),
                prefill_graphs={},
                stage_graphs={
                    (op, d, size): NS(replays=0)
                    for size in (1, 2, 4)
                    for op, d in (
                        (LoopOp.PRELUDE, 0),
                        (LoopOp.CORE, 0),
                        (LoopOp.CORE, 1),
                        (LoopOp.CODA, 0),
                    )
                },
            )
            worker.model_runner = NS(
                _loop_cudagraph_manager=manager,
                _loop_input_builder=NS(tp_graph_padding=True, clear_prepared_batch=Mock()),
            )
            self.workers.append(worker)

    def get_tokenizer(self):
        return None

    def collective_rpc(self, name, *, kwargs, timeout):
        return [getattr(w, name)(**kwargs) for w in self.workers]

    def generate(self, prompts, params, *, use_tqdm):
        batched = isinstance(prompts, list)
        for worker in self.workers:
            runner = worker.model_runner
            if runner._loop_input_builder.tp_graph_padding:
                for (_, _, size), entry in runner._loop_cudagraph_manager.stage_graphs.items():
                    if size == ({2: 2, 3: 4}[len(prompts)] if batched else 1):
                        entry.replays += params.max_tokens - 1
        return [
            NS(
                finished=True,
                prompt_token_ids=p["prompt_token_ids"],
                outputs=[NS(finish_reason="length", token_ids=list(range(params.max_tokens)))],
            )
            for p in (prompts if batched else [prompts])
        ]


def test_resident_stage_comparison(tmp_path, monkeypatch):
    assert m1.ROUNDS["decode-graph"] == ("graph",)
    assert m1.environment(tmp_path, "graph")["VLLM_PLUGINS"] == m1.RLT_PLUGINS
    config = m1_job.options("graph", 2048)
    assert not config["enforce_eager"] and not config["async_scheduling"]
    assert config["worker_cls"].endswith(".LoopNPUWorker")
    assert config["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    monkeypatch.setattr(decode_graph, "prepare_prompt", lambda *a, **k: NS(ids=[9, 10, 11]))
    monkeypatch.setattr(decode_graph, "drain", lambda *args: 0)
    info = {}
    engine = Engine()
    decode_graph.measure_graph(engine, tmp_path, info)
    comparison = info["comparison"]
    assert comparison["complete"] and comparison["verified_ranks"] == list(range(8))
    assert comparison["padded_replays_per_rank"] == dict.fromkeys(REGIONS.values(), 7)
    legs = comparison["legs"]
    for name in ("graph0", "graph1", "graph2"):
        assert legs[name]["replays_per_rank"] == dict.fromkeys(REGIONS.values(), 63)
    for name in ("eager", "prefill_only"):
        assert legs[name]["replays_per_rank"] == dict.fromkeys(REGIONS.values(), 0)
    assert comparison["vs_graph0"]["eager"]["first_difference"] is None
    for worker in engine.workers:
        worker.model_runner._loop_input_builder.clear_prepared_batch.assert_called_once()


def test_graph_evidence_rejects_missing_rank_and_silent_fallback(tmp_path):
    engine = Engine()
    before = decode_graph.snapshot(engine, tmp_path, "initial")
    with pytest.raises(CheckFailed, match="unexpected_stage_replays"):
        decode_graph.replay_delta(before, before, 1, 63)
    bad = engine.workers[-1].model_runner._loop_cudagraph_manager
    bad.stage_graphs[LoopOp.CORE, 1, 4].replays += 1
    with pytest.raises(CheckFailed, match="rank_7"):
        decode_graph.snapshot(engine, tmp_path, "partial")
    engine.workers.pop()
    with pytest.raises(CheckFailed, match="missing_graph_rank"):
        decode_graph.snapshot(engine, tmp_path, "missing")


@pytest.fixture
def prefill_engine(monkeypatch):
    engine = Engine()
    width = m1_job.PREFILL_TOKENS
    for worker in engine.workers:
        manager = worker.model_runner._loop_cudagraph_manager
        manager.exact_prefill_sizes = (width,)
        manager.prefill_graphs = {
            (op, d, width): NS(replays=0) for op, d, s in manager.stage_graphs if s == 1
        }
    original = engine.generate
    core = engine.llm_engine.engine_core
    core.get_output = lambda: NS(outputs=[NS(new_token_ids=[1])])

    def generate(prompt, params, **kwargs):
        for worker in engine.workers:
            manager = worker.model_runner._loop_cudagraph_manager
            if not isinstance(prompt, list):
                n = len(prompt["prompt_token_ids"])
                sizes = manager.exact_prefill_sizes
                bucket = (
                    next((s for s in sizes if n <= s), None)
                    if len(sizes) > 1
                    else (n if n in sizes else None)
                )
                for (_, _, width), entry in manager.prefill_graphs.items():
                    if width == bucket:
                        entry.replays += 1
        for _ in range(params.max_tokens):
            core.get_output()
        return original(prompt, params, **kwargs)

    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(prefill_graph, "fixed_prompt", lambda _, n: list(range(n)))
    monkeypatch.setattr(prefill_graph, "drain", lambda *args: 0)
    monkeypatch.setattr(decode_graph, "prepare_prompt", lambda *a, **k: NS(ids=[9, 10, 11]))
    monkeypatch.setattr(decode_graph, "drain", lambda *args: 0)
    return engine


def test_fixed_prefill_ttft_and_decode_counters(tmp_path, prefill_engine):
    assert m1.ROUNDS["prefill-graph"] == ("prefill",)
    assert m1_job.options("prefill", 2048)["additional_config"] == {
        "rlt_ascend_prefill_tokens": m1_job.PREFILL_TOKENS
    }
    assert "additional_config" not in m1_job.options("graph", 2048)
    info = {}
    prefill_graph.measure_prefill(prefill_engine, tmp_path, info)
    report = info["comparison"]
    assert report["complete"] and report["ttft_speedup"] > 0
    assert all(row["first_difference"] is None for row in report["graph_vs_eager"])
    for key, leg in report["legs"].items():
        prefill = int(key == "warmup" or key.startswith("graph"))
        assert leg["prefill_per_rank"] == dict.fromkeys(REGIONS.values(), prefill)
        assert leg["decode_per_rank"] == dict.fromkeys(REGIONS.values(), 1)


def test_aclgraph_one_load_and_independent_controls(tmp_path, prefill_engine, monkeypatch):
    import vllm

    assert m1.ROUNDS["aclgraph"] == ("aclgraph",)
    assert m1.environment(tmp_path, "aclgraph")["VLLM_PLUGINS"] == m1.RLT_PLUGINS
    loader = Mock(return_value=prefill_engine)
    monkeypatch.setattr(vllm, "LLM", loader)
    monkeypatch.setenv("MODEL_DIR", "/test")
    for name in ("check_idle", "npu_snapshot", "check_visible", "check_plugin", "inventory"):
        monkeypatch.setattr(m1_job, name, Mock(return_value=None))
    shutdown = prefill_engine.llm_engine.engine_core.shutdown = Mock()
    info = {}
    m1_job.run_job(tmp_path, "aclgraph", {"budget": 2048}, info)
    loader.assert_called_once_with(model="/test", **m1_job.options("prefill", 2048))
    shutdown.assert_called_once()
    assert info["decode"]["complete"] and info["prefill"]["complete"]
    assert info["decode"]["legs"]["graph0"]["replays_per_rank"]["core1"] == 63
    assert info["decode"]["pair_replays_per_rank"] == dict.fromkeys(REGIONS.values(), 7)
    assert info["decode"]["padded_replays_per_rank"]["core0"] == 7
    assert info["decode"]["legs"]["eager"]["replays_per_rank"]["core0"] == 0
    assert info["prefill"]["legs"]["graph0"]["prefill_per_rank"]["core1"] == 1
    assert info["prefill"]["legs"]["eager0"]["prefill_per_rank"]["core1"] == 0
    assert info["prefill"]["legs"]["eager0"]["decode_per_rank"]["core1"] == 1
    assert json.loads((tmp_path / "aclgraph.json").read_text()) == info
    assert (tmp_path / "graph-graph0-ranks.json").exists()
    assert (tmp_path / "graph-prefill_graph0-ranks.json").exists()
    summary = dict(
        round="aclgraph",
        status="INCOMPLETE",
        phase="done",
        exit=2,
        elapsed_s=100,
        jobs={"aclgraph": info},
        environment={"git_sha": "a" * 40},
    )
    feedback = m1.feedback(summary)
    assert len(feedback.encode()) < m1.TOTAL_LIMIT and "omitted" not in feedback


def test_aclgraph_prefill_failure_keeps_decode_evidence(tmp_path, prefill_engine):
    for worker in prefill_engine.workers:
        worker.model_runner._loop_cudagraph_manager.exact_prefill_sizes = ()
    with pytest.raises(CheckFailed, match="missing_prefill_capture"):
        decode_graph.measure_graph(prefill_engine, tmp_path, {}, include_prefill=True)
    info = json.loads((tmp_path / "aclgraph.json").read_text())
    assert info["decode"]["legs"]["graph2"]["replays_per_rank"]["coda"] == 63
    assert not info["decode"]["complete"] and not info["prefill"]["complete"]
    assert info["progress"]["stage"] == "prefill_inventory"


def test_multiple_prefill_buckets_and_eager_pairs(tmp_path, prefill_engine):
    assert m1.ROUNDS["prefill-buckets"] == ("buckets",)
    for worker in prefill_engine.workers:
        manager = worker.model_runner._loop_cudagraph_manager
        manager.exact_prefill_sizes = m1_job.PREFILL_BUCKETS
        manager.prefill_graphs = {
            (op, d, width): NS(replays=0)
            for op, d, _ in manager.prefill_graphs
            for width in m1_job.PREFILL_BUCKETS
        }
    info = {}
    prefill_graph.measure_buckets(prefill_engine, tmp_path, info)
    summary = info["buckets"]
    assert summary["complete"]
    assert all(row["agreement"]["matches"] == 2 for row in summary["rows"])
    assert [row["bucket"] for row in summary["rows"]] == [
        64,
        64,
        128,
        128,
        128,
        256,
        256,
        256,
        None,
        64,
    ]


@pytest.mark.parametrize("dp", [2, 4])
def test_hybrid_engine_and_replay_evidence(tmp_path, monkeypatch, dp):
    import asyncio

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from experiments.glm54_ascend import hybrid, one_pass_host

    job, tp = f"dp{dp}", 8 // dp
    name = f"hybrid-{job}"
    assert name in m1.EXPLORATORY_ROUNDS and m1.ROUNDS[name] == (job,)
    assert one_pass_host.GRAPH_ROUNDS[name] == (job, ("hybrid",))
    assert m1.environment(tmp_path, job)["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    config = m1_job.options(job, 2048)
    args = AsyncEngineArgs(model="local", **config)
    assert args.tensor_parallel_size == tp
    assert args.enable_expert_parallel and not args.async_scheduling and not args.enforce_eager
    assert args.data_parallel_size_local == args.data_parallel_size == dp
    assert "additional_config" not in config

    workers = Engine().workers
    idle = [0] * len(workers)

    async def rpc(method, target, timeout, args, kwargs):
        assert method == "collective_rpc" and timeout > 0
        if target == "glm54_inventory":
            return [[{"rank": d * tp + t} for t in range(tp)] for d in range(dp)]
        assert target == "glm54_graph_snapshot"
        rows = [
            dict(w.glm54_graph_snapshot(), dp=r // tp, dummy=idle[r], peak_allocated_mib=42 + r)
            for r, w in enumerate(workers)
        ]
        return [rows[i : i + tp] for i in range(0, 8, tp)]

    async def generate(prompt, params, request_id, data_parallel_rank):
        count = params.max_tokens
        for rank, worker in enumerate(workers):
            manager = worker.model_runner._loop_cudagraph_manager
            for (_, _, size), entry in manager.stage_graphs.items():
                if size == 1:
                    entry.replays += count - 1
                    if rank // tp != data_parallel_rank:
                        idle[rank] += count - 1
        yield NS(finished=False)
        yield NS(finished=True, outputs=[NS(token_ids=[data_parallel_rank] * count)])

    engine = NS(
        engine_core=NS(call_utility_all_async=rpc),
        generate=generate,
        get_tokenizer=lambda: NS(encode=lambda *a, **k: [1, 2]),
        shutdown=Mock(),
    )
    monkeypatch.setattr(AsyncLLM, "from_engine_args", lambda args: engine)
    monkeypatch.setenv("MODEL_DIR", "local")
    monkeypatch.setattr(hybrid, "verify_inventory", lambda rows, *args: len(rows))
    info = {}
    asyncio.run(hybrid.run_hybrid(tmp_path, job, config, info))
    engine.shutdown.assert_called_once_with()
    assert info["verified_8_ranks"] == 8
    result = info["hybrid"]
    assert result["complete"] and not result["same_output"]
    assert (
        result["solo_per_stage"] == result["repeat_per_stage"] == dict.fromkeys(REGIONS.values(), 7)
    )
    assert [s["dp"] for s in result["skew"]] == list(range(dp))
    assert result["peak_allocated_mib"] == list(range(42, 50))

    # A missing idle join or a duplicated TP lane must invalidate collection.
    before = asyncio.run(hybrid.snapshot(engine, tmp_path, "start"))
    after = asyncio.run(hybrid.snapshot(engine, tmp_path, "end"))
    for row in after:
        for stage in REGIONS.values():
            row["counts"][1][stage] += 7
    with pytest.raises(CheckFailed, match="wrong_idle"):
        hybrid.check_solo(before, after, 0)
    invalid = [{"rank": i, "dp_tp": [0, 0]} for i in range(8)]
    with pytest.raises(CheckFailed, match="missing_dp_tp_lane"):
        m1_job.verify_inventory(invalid, tmp_path, job, 2048)
    workers.pop()
    with pytest.raises(CheckFailed, match="missing_graph_rank"):
        asyncio.run(hybrid.run_hybrid(tmp_path, job, config, {}))
    assert engine.shutdown.call_count == 2
