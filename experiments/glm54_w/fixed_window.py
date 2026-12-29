"""Experiment-only initialization matching the D arm of P11."""

from vllm_rlt.core.async_scheduler import LoopAsyncScheduler

from . import plan


class MidGraphScheduler(LoopAsyncScheduler):
    """Retain the engine's initial in-flight window when narrowing each step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            plan.VARIANT != "D"
            or self.max_num_scheduled_tokens != plan.BUDGET
            or self.prefill_window != plan.PREFILL_WINDOW
            or self._adaptive_prefill
        ):
            raise ValueError("Expected the fixed P11 window and engine ceiling")
        self.max_num_scheduled_tokens = self.prefill_chunk_size = plan.SCHEDULE_LIMIT
