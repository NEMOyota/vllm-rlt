"""Exercise the disposable TP8 benchmark using the real worker counter RPC."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from experiments.glm54_ascend import decode_graph, m1, m1_job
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
                    if size == (4 if batched else 1):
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
