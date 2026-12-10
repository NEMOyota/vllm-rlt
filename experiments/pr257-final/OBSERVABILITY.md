# Reading the preemption counter

In the pinned plugin, `LoopScheduler._try_preempt_for_kv` selects a running replayable victim after KV allocation failed. `_preempt_request` frees its pages and calls `reset_preempted_request`. That helper increments the request's own preemption count. `LoopScheduler.make_stats` constructs `SchedulerStats` without populating the per-iteration preemption count consumed by the pinned vLLM metrics logger.

The TP2 calibration produced real eviction records while the exported `vllm:num_preemptions_total` remained zero. Use the observed victim, its committed history, owned blocks, reset, subsequent worker plan and completion as evidence. Preserve the metric disagreement. This is a separate observability finding; a Prometheus threshold alone would give a false negative on this candidate.
