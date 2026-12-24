"""Use the upstream worker lifecycle with the loop model runner."""

from vllm.v1.worker.gpu_worker import Worker

from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.model_runner import LoopModelRunner, create_loop_model_runner


class LoopWorker(Worker):
    def _make_model_runner(self):
        return create_loop_model_runner(self, LoopModelRunner)

    def execute_loop_step(self, scheduler_output: LoopSchedulerOutput):
        """Run both native worker hooks, with a single reply from the output rank."""
        try:
            result = self.execute_model(scheduler_output)
            return self.sample_tokens(None) if result is None else result
        except Exception as exc:
            # WorkerProc only forwards Exceptions from the reply rank. A failure
            # on any peer must reach the MP worker monitor, never retry a pass.
            raise SystemExit(f"Fused loop step failed: {exc}") from exc
