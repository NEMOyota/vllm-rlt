"""Use the upstream worker lifecycle with the loop model runner."""

from vllm.logger import init_logger
from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.model_runner import (
    LoopModelRunner,
    create_loop_model_runner,
    execute_loop_step,
)

logger = init_logger(__name__)


class LoopWorker(Worker):
    def _make_model_runner(self):
        return create_loop_model_runner(self, LoopModelRunner)

    def execute_loop_step(self, scheduler_output: LoopSchedulerOutput):
        return execute_loop_step(self, scheduler_output, logger)
