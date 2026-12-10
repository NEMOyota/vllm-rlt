# Reading the preemption counter

In the pinned plugin, `LoopScheduler._try_preempt_for_kv` selects a running replayable victim after KV allocation failed. `_preempt_request` frees its pages and calls `reset_preempted_request`. That helper increments the request's own preemption count. `LoopScheduler.make_stats` constructs `SchedulerStats` without populating the per-iteration preemption count consumed by the pinned vLLM metrics logger.

The TP2 calibration produced real eviction records while the exported `vllm:num_preemptions_total` remained zero. Use the observed victim, its committed history, owned blocks, reset, subsequent worker plan and completion as evidence. Preserve the metric disagreement. This is a separate observability finding; a Prometheus threshold alone would give a false negative on this candidate.

On the pinned source, the native metrics logger reads SchedulerStats.num_preempted_reqs; its default is zero. A small independent fix could count actual KV evictions during each native stats interval and report the delta once via LoopScheduler.make_stats. A zero-eviction control, one-eviction interval, then a second zero-eviction interval on the same service would catch both missing and duplicate reporting. This experiment does not change production metrics.
