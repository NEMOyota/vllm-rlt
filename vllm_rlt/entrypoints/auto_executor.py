"""Keep vLLM's backend resolution and honor explicit CLI choices."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models import register_model_config
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from vllm_rlt.plugin import LOOP_MODELS

logger = init_logger(__name__)
_implicit_backend = ContextVar("rlt_implicit_backend", default=False)


@contextmanager
def executor_selection(backend: object) -> Iterator[None]:
    # ParallelConfig resolves None before the model hook runs. Keep the
    # original intent local to this CLI invocation, including nested launches.
    implicit = backend is None
    if implicit:
        for architecture in LOOP_MODELS:
            if architecture not in MODELS_CONFIG_MAP:
                register_model_config(architecture, _LoopExecutorConfig)
    token = _implicit_backend.set(implicit)
    try:
        yield
    finally:
        _implicit_backend.reset(token)


class _LoopExecutorConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        parallel = vllm_config.parallel_config
        if not _implicit_backend.get() or parallel.distributed_executor_backend != "mp":
            return
        # vLLM enables iteration timing only for its built-in backend names.
        if vllm_config.gpu_iteration_timing:
            return

        from vllm_rlt.worker.multiproc_executor import can_combine_loop_steps

        if can_combine_loop_steps(vllm_config):
            parallel.distributed_executor_backend = (
                "vllm_rlt.worker.multiproc_executor.LoopMultiprocExecutor"
            )
            logger.info("Using LoopMultiprocExecutor for async TP (native output rank)")
