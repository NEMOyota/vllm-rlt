"""Ascend NPU model runner integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config
from vllm_rlt.worker.model_runner import LoopModelRunner
from vllm_rlt.worker.npu_graph import LoopAscendGraphManager, _torch_npu

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.model_runner import BatchReqState

    from vllm_rlt.config import LoopRuntimeConfig


class LoopNPUModelRunner(LoopModelRunner, NPUModelRunner):
    """Execute loop operations on Ascend NPUs through vLLM-Ascend's MRv2 runner."""

    update_stream: Any

    def _use_early_uva_release(self, vllm_config: VllmConfig, options: LoopRuntimeConfig) -> bool:
        del vllm_config, options
        return False

    def _make_device_event(self) -> Any:
        return _torch_npu().Event(blocking=True)

    def _base_gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        batch, uniform = super()._base_gather_batch_req_state(scheduler_output, dummy_run)
        # MRv2 can classify a one-token prefill tail as decode. Veto it
        # before the DP vote so the entire EP group stays on eager prefill.
        if self.dp_size > 1 and batch is not None and batch.has_prefill:
            return batch._replace(decode_graph_eligible=False), None
        return batch, uniform

    def _empty_device_cache(self) -> None:
        _torch_npu().empty_cache()

    def _free_device_memory(self) -> int:
        npu = _torch_npu()
        if hasattr(npu, "mem_get_info"):
            return int(npu.mem_get_info(self.device)[0])
        return super()._free_device_memory()

    def _make_loop_graph_manager(
        self, vllm_config: VllmConfig, graph_mode: CUDAGraphMode | None
    ) -> LoopAscendGraphManager | None:
        if graph_mode is None or graph_mode.decode_mode() is not CUDAGraphMode.FULL:
            return None
        model = getattr(vllm_config, "model_config", None)
        if is_glm_loop_text_config(getattr(model, "hf_text_config", None)):
            # MRv2 dispatch reads self.compilation_config and must stay NONE.
            # GLM and its SFA indexer read vllm_config during load and KV init.
            # Share the layer registries, but give them the real capture mode.
            self.compilation_config = copy(vllm_config.compilation_config)
            vllm_config.compilation_config.cudagraph_mode = graph_mode
        if self.update_stream is None:
            self.update_stream = _torch_npu().Stream()
        return LoopAscendGraphManager(vllm_config, graph_mode, self.update_stream)
