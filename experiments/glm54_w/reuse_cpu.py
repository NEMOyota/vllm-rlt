"""CPU integration checks against the pinned, unpacked product (explicit pytest target)."""

from types import SimpleNamespace as NS

import torch
from vllm.config import CUDAGraphMode
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.forward_context import override_forward_context
from vllm.utils.import_utils import resolve_obj_by_qualname

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w.ablation_run import delta
from experiments.glm54_w.reuse_worker import ReuseWorker
from tests.reference import glm54_ascend as toy
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.input_batch import LoopInputBuilder
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch, loop_execution

pytest_plugins = ("tests.plugin.conftest", "tests.plugin.test_glm_loop_ascend")


def test_launch_options():
    opts = ap.engine_options("reuse", "resident")
    args = AsyncEngineArgs(model="unused", **opts)
    assert args.async_scheduling and args.tensor_parallel_size == 8 and args.data_parallel_size == 1
    assert args.enable_expert_parallel and args.gpu_memory_utilization == 0.96
    assert args.num_gpu_blocks_override is args.kv_cache_memory_bytes is None
    assert resolve_obj_by_qualname(opts["worker_extension_cls"]) is ReuseWorker
    assert resolve_obj_by_qualname(opts["scheduler_cls"]) is LoopAsyncScheduler


def _decode(model, manager, start):
    ids = torch.arange(start, start + 4)
    positions = torch.stack([ids + 1, ids + 2, ids + 3])
    store = {}
    keys = tuple((str(i), i, start, 1, False) for i in range(3))
    prepared = PreparedBatch(keys, NS(), NS())
    with override_forward_context(NS(attn_metadata={}, all_moe_layers=None, moe_layer_index=0)):
        reference = model(ids, positions)
        for op, depth in toy.STAGES:
            spans = tuple(LoopSpan(str(i), start, 1, depth) for i in range(3))
            step = LoopExecution(op, spans, store, {}, manager)
            step.ordered_spans = spans
            step.prepared_batch = prepared
            step.is_uniform_decode = True
            step.cudagraph_mode_override = CUDAGraphMode.FULL
            token = loop_execution.set(step)
            try:
                out = model(ids, positions)
            finally:
                loop_execution.reset(token)
            if op is LoopOp.CORE and depth == 0:
                for buf in model._rlt.buffers.values():
                    buf.fill_(toy.POISON)
        torch.testing.assert_close(out[:3], reference[:3], rtol=0, atol=0)
        assert not store and prepared.packed_state is None


def test_real_graph_tables_switch_without_reloading_model(stage_graphs, monkeypatch):
    model, runner, manager, layout = stage_graphs
    model.vllm_config.additional_config = ap.engine_options("reuse", "resident")[
        "additional_config"
    ]
    runner._loop_input_builder = LoopInputBuilder()
    runner._pending_loop_output = None
    runner._loop_states, runner._draft_states = {}, {}
    runner.capture_model = lambda **kw: manager.warmup(runner, layout, **kw)
    worker = ReuseWorker()
    worker.rank, worker.model_runner = 0, runner
    monkeypatch.setattr(
        torch, "npu", NS(synchronize=lambda: None, is_available=lambda: False), raising=False
    )
    worker.init_worker_extension()
    runner.capture_model(profile_only=True)
    manager.discard_profile_captures()
    runner.capture_model()
    tables = manager.unlinked_graphs, manager.stage_graphs
    assert len(tables[0]) == len(tables[1]) == 8
    for i, arm in enumerate((*ap.REUSE_ARMS, "control")):
        result = worker.w_begin_arm("reuse", arm)
        assert result["allowed"]["inputs"] is (arm != "control")
        assert manager.stage_graphs is tables[int(arm == "linked")]
        retained = arm in ("anchors", "linked")
        if retained:
            assert result["probe"] == dict(groups=7, packed=0, reordered=0)
        before = worker.w_observe("reuse", arm == "control")
        _decode(model, manager, 1 + i)
        counts = delta(before, worker.w_observe("reuse", arm == "control"))
        assert counts["anchor_restored"] == int(retained)
        assert counts["anchor_fallback"] == int(not retained)
        assert counts["consumer_replays"] == 3
        assert counts["input_copies"] == (0 if arm == "linked" else 3)
        for stage in ("core0", "core1", "coda"):
            assert counts["direct/" + stage] == int(arm == "linked")
