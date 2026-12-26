"""Ascend NPU worker lifecycle integrating vLLM-Ascend with loop execution."""

from __future__ import annotations

from vllm.config import VllmConfig
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.worker import NPUWorker

from vllm_rlt.core.loop_types import LoopOp
from vllm_rlt.worker.model_runner import create_loop_model_runner
from vllm_rlt.worker.npu_model_runner import LoopNPUModelRunner


class LoopNPUWorker(NPUWorker):
    """Ascend worker lifecycle paired with :class:`LoopNPUModelRunner`."""

    vllm_config: VllmConfig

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
        glm = is_glm_loop_text_config(getattr(model, "hf_text_config", None))
        if glm:
            from vllm_rlt.plugin import register_glm_models

            register_glm_models()
        model_runner = create_loop_model_runner(self, LoopNPUModelRunner, allow_dp=glm)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            from vllm_ascend.worker.worker import initialize_static_kernel_runtime

            initialize_static_kernel_runtime(self.vllm_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner

    def execute_dp_dummy_batch(self, op_value: str, depth: int = 0):
        return self.model_runner.execute_dp_dummy_batch(
            LoopOp(op_value), depth=depth, run_dummy=super().execute_dummy_batch
        )
