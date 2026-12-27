"""Ascend NPU worker lifecycle integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from collections.abc import Mapping

from vllm.config import VllmConfig
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.worker import NPUWorker

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.worker.model_runner import create_loop_model_runner
from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner


class LoopNPUWorker(NPUWorker):
    """Ascend worker lifecycle paired with :class:`LoopNPUModelRunner`."""

    vllm_config: VllmConfig

    def determine_available_memory(self) -> int:
        """Allow extra headroom without bypassing Ascend's profiling or hybrid planner."""
        cfg = self.vllm_config
        floor = LoopRuntimeConfig.from_additional_config(
            cfg.additional_config if isinstance(cfg.additional_config, Mapping) else None
        ).ascend_kv_headroom_bytes
        if floor and (
            self.cache_config.kv_cache_memory_bytes is not None
            or self.cache_config.num_gpu_blocks_override is not None
        ):
            raise ValueError("KV headroom requires automatic memory and block sizing")
        budget = super().determine_available_memory()
        self._rlt_profiled_kv_bytes = int(budget)
        if not floor:
            return budget
        non_kv = getattr(self, "_profiled_non_kv_memory", None)
        if non_kv is None:
            raise RuntimeError("Ascend did not publish a non-KV memory profile")
        available = int(self.init_snapshot.free_memory) - int(non_kv) - floor
        if available <= 0:
            raise ValueError("No KV memory left after the requested HBM headroom")
        # Preserve stricter native reductions. Never charge existing slack twice.
        limited = min(int(budget), available)
        self.available_kv_cache_memory_bytes = limited
        return limited

    def kv_budget_report(self) -> dict[str, int | None]:
        """Budget is per rank. Physical capacity is coordinated by vLLM."""
        config = getattr(self.model_runner, "kv_cache_config", None)
        return {
            "profiled_kv_bytes": getattr(self, "_rlt_profiled_kv_bytes", None),
            "budget_bytes": getattr(self, "available_kv_cache_memory_bytes", None),
            "num_blocks": getattr(config, "num_blocks", None),
            "initial_free_bytes": int(self.init_snapshot.free_memory),
            "profiled_non_kv_bytes": getattr(self, "_profiled_non_kv_memory", None),
        }

    def _make_model_runner(self):
        if (
            self.parallel_config.data_parallel_size == 1
            and self.parallel_config.pipeline_parallel_size == 1
            and getattr(getattr(self, "vllm_config", None), "is_mm_encoder_only", False)
        ):
            return super()._make_model_runner()

        # The upstream ascend_model plugin also registers both GLM names.
        # Worker plugin discovery order is unspecified. Resolve the collision
        # only for a loop worker, before the outer and nested LM are loaded.
        from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config

        model = getattr(getattr(self, "vllm_config", None), "model_config", None)
        if is_glm_loop_text_config(getattr(model, "hf_text_config", None)):
            from vllm_rlt.plugin import register_glm_models

            register_glm_models()
        model_runner = create_loop_model_runner(self, LoopNPUModelRunner)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            from vllm_ascend.worker.worker import initialize_static_kernel_runtime

            initialize_static_kernel_runtime(self.vllm_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner
