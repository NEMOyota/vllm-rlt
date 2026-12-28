"""Send one RPC for a loop step with a known, grammar-free sampling phase."""

from collections.abc import Mapping
from concurrent.futures import Future
from functools import cached_property
from typing import cast

from vllm import envs
from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.outputs import ModelRunnerOutput

from vllm_rlt.config import ASYNC_LOOP_SCHEDULER, GPU_LOOP_WORKER, LoopRuntimeConfig
from vllm_rlt.core.loop_types import has_draft_work
from vllm_rlt.core.output import LoopSchedulerOutput


def _supports_local_queue(config: VllmConfig) -> bool:
    """The async EngineCore queue pairs nonempty generation steps with sampling."""
    parallel = config.parallel_config
    scheduler = config.scheduler_config
    return (
        scheduler.async_scheduling is True
        and config.max_concurrent_batches > 1
        and config.model_config.runner_type == "generate"
        and not config.is_mm_encoder_only
        # One local TP group. The native world size includes PP and PCP.
        and parallel.nnodes == 1
        and parallel.world_size_across_dp == parallel.tensor_parallel_size > 1
        # Fused workers fail stop. Leave fault recovery to native MP.
        and not parallel.enable_fault_tolerance
    )


def can_combine_loop_steps(config: VllmConfig) -> bool:
    """Keep the CLI's automatic selection restricted to the original CUDA path."""
    return (
        current_platform.is_cuda()
        and config.parallel_config.worker_cls == GPU_LOOP_WORKER
        and config.scheduler_config.scheduler_cls == ASYNC_LOOP_SCHEDULER
        and _supports_local_queue(config)
    )


class LoopMultiprocExecutor(MultiprocExecutor):
    """Keep the native batch queue, futures and output rank."""

    _step_result: Future[ModelRunnerOutput] | None = None

    @cached_property
    def _combine_steps(self) -> bool:
        return can_combine_loop_steps(self.vllm_config)

    @cached_property
    def _self_speculation(self) -> bool:
        return LoopRuntimeConfig.from_additional_config(
            cast(Mapping[str, object], self.vllm_config.additional_config)
        ).self_speculation

    def can_fuse_step(self, step: SchedulerOutput, non_block: bool) -> bool:
        # Connector aggregators are installed after executor construction.
        # Native MP collects every rank in that case, even with a unique reply rank.
        return (
            non_block
            and self._combine_steps
            and isinstance(step, LoopSchedulerOutput)
            and step.op is not None
            and step.total_num_scheduled_tokens > 0
            and self.kv_output_aggregator is None
            and self.ec_output_aggregator is None
            and (not self._self_speculation or not has_draft_work(step.spans))
        )

    def execute_model(self, scheduler_output: SchedulerOutput, non_block: bool = False):
        if self._step_result is not None:
            raise RuntimeError("Previous loop step still awaits sample_tokens")
        if not self.can_fuse_step(scheduler_output, non_block):
            return super().execute_model(scheduler_output, non_block)
        self._step_result = self.collective_rpc(
            "execute_loop_step",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            non_block=True,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )
        return self._step_result

    def sample_tokens(self, grammar_output: GrammarOutput | None, non_block: bool = False):
        result = self._step_result
        if result is None:
            return super().sample_tokens(grammar_output, non_block)
        self._step_result = None
        return result if non_block else result.result()


class GlmAscendMultiprocExecutor(LoopMultiprocExecutor):
    """Explicit GLM backend. Reuse the native MP queue and per-stage receipts."""

    @cached_property
    def _combine_steps(self) -> bool:
        from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
        from vllm_rlt.models.glm_loop.config import is_glm_loop_text_config
        from vllm_rlt.models.glm_loop.fcfs import GlmFcfsScheduler

        config = self.vllm_config
        if not (
            current_platform.device_type == "npu"
            and config.parallel_config.worker_cls == "vllm_rlt.worker.npu_worker.LoopNPUWorker"
            and is_glm_loop_text_config(config.model_config.hf_text_config)
            and _supports_local_queue(config)
            and config.kv_transfer_config is None
            and config.ec_transfer_config is None
            and config.speculative_config is None
            and not self._self_speculation
        ):
            return False
        scheduler = config.scheduler_config.get_scheduler_cls()
        return scheduler is LoopAsyncScheduler or issubclass(scheduler, GlmFcfsScheduler)

    def can_fuse_step(self, step: SchedulerOutput, non_block: bool) -> bool:
        return (
            super().can_fuse_step(step, non_block)
            and not step.has_structured_output_requests
            and not step.pending_structured_output_tokens
            and not step.scheduled_spec_decode_tokens
        )
