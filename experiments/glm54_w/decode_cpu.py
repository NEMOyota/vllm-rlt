"""Explicit pytest target against the extracted #315 product and its vLLM dependency."""

from types import SimpleNamespace as NS

import torch
from vllm.config import CUDAGraphMode
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import decode_plan, plan
from experiments.glm54_w.decode_worker import DecodeWorker
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.graph_utils import get_full_decode_sizes
from vllm_rlt.worker.input_batch import LoopInputBuilder
from vllm_rlt.worker.loop_execution import LoopExecution

pytest_plugins = ("tests.plugin.test_glm_loop_ascend",)


def test_three_masks_use_one_315_capture(stage_graphs, monkeypatch):
    opts = ap.engine_options("decode", "resident")
    args = AsyncEngineArgs(model="unused", **opts)
    assert args.gpu_memory_utilization == 0.96
    assert args.num_gpu_blocks_override is args.kv_cache_memory_bytes is None
    assert resolve_obj_by_qualname(opts["worker_extension_cls"]) is DecodeWorker
    model, runner, graphs, layout = stage_graphs
    config = model.vllm_config
    config.scheduler_config.max_num_seqs = 32
    config.compilation_config.decode_cudagraph_capture_request_sizes = list(ap.DECODE_POOL)
    config.compilation_config.max_decode_cudagraph_capture_tokens = 32
    config.compilation_config.max_cudagraph_capture_size = 32
    graphs.decode_sizes = get_full_decode_sizes(config)
    assert graphs.decode_sizes == ap.DECODE_POOL
    graphs.warmup(runner, layout)
    assert len(graphs.stage_graphs) == 48
    physical = dict(graphs.stage_graphs)
    runner.parallel_config.tensor_parallel_size = 8
    builder = runner._loop_input_builder = LoopInputBuilder()
    builder.tp_graph_padding = True
    runner._pending_loop_output = None
    runner._loop_states, runner._draft_states = {}, {}
    runner._execute_loop_group = lambda step: None
    monkeypatch.setattr(torch, "npu", NS(synchronize=lambda: None), raising=False)
    worker = DecodeWorker()
    worker.rank, worker.model_runner = 0, runner
    calibration = decode_plan.calibrate({6: 15, 10: 10, 20: 7, 28: 9})
    for arm in "ABC":
        sizes = decode_plan.mask(arm, calibration)
        worker.w_begin_arm("decode", arm, sizes)
        for n in range(1, 33):
            spans = tuple(LoopSpan(str(i), 1, 1, 0) for i in range(n))
            step = LoopExecution(LoopOp.PRELUDE, spans, {}, {}, graphs)
            desc = builder._pad_graph_inputs(
                runner,
                step,
                NS(num_tokens=n, has_prefill=False),
                BatchExecutionDescriptor(CUDAGraphMode.NONE, n, n),
                spans,
            )
            assert desc.cg_mode is CUDAGraphMode.FULL
            assert desc.num_tokens == next(width for width in sizes if width >= n)
        assert all(graphs.stage_graphs[key] is entry for key, entry in physical.items())
    assert len(plan.SIZES) == len(calibration["sizes"])
