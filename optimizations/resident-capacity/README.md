# KV sharing under a fixed resident budget

Each round ran four arms on the same physical card (cards 0–5). W4 submitted 32 requests with 4,096 input and 128 output tokens, a 3,072-token shared prefix and seed 797543261. All arms used 5,280 physical blocks. A and C disabled caching at resident limits of 4 and 32. B and I enabled it at the same two limits. The same-limit C/I comparison measures cache sharing with capacity available. B/I isolates raising the limit with caching enabled. A/B measures caching at limit 4. A/C measures the limit with caching disabled.

| Six-round paired median | 910B3 | 910B4 |
| --- | --- | --- |
| A → B, output tok/s | +13.45% | +11.40% |
| B → I, output tok/s | +65.60% | +74.04% |
| C → I, output tok/s | +79.26% | +85.40% |
| C → I, output tok/s including primer | +74.80% | +80.88% |
| C → I, TTFT P95 | −57.84% | −59.92% |
| C → I, TPOT P50 | +57.00% | +54.45% |

The C and I audits observed 5 and 15 live requests. Mean decode batch size was 4.54 and 10.62. An average decode batch and a time-weighted average of resident requests measure different things. The reported peak active blocks for I were 5,088 (768 shared and 4,320 private). Live blocks drained to zero. Cache-only blocks can remain after drain. Maxima for different counters can occur at different times.

B3 contributed six formal pairs per comparison. B4 timings are diagnostic because of a repeatable token difference across resident limits. The 48 target and inclusive rates reconcile with the rounded wall and primer values. The original request-level files were unavailable for a second output comparison. The final Phase 2 W4 BD experiment used different arms.

[48 timing arms](arms.csv) · [40 reported ranges, including TPOT and E2E](reported-paired-ranges.csv) · [Group residency and separate card audits](residency.csv) · [Reconciled source](../sources/resident-reconciliation.txt)

[Pinned benchmark](https://github.com/NEMOyota/vllm-rlt/blob/0991023d31208cf6e10dba6098d013be2cc24c73/benchmarks/ascend_prefix_resident_capacity.py) · [Revisions and fixture settings](../experiment-index.csv) · [Available round measurements](../paired-rounds.csv) · [Pair medians and ranges](../round-statistics.csv) · [Correctness by comparison](../correctness-results.csv)


The historical capacity benchmark originated at [fdea21e](https://github.com/NEMOyota/vllm-rlt/blob/fdea21e9411dc02fa31763758625a4e3a49681c7/benchmarks/ascend_prefix_resident_capacity.py). The 606a60c entry in the index identifies the Ascend cache enablement. This study reused the scheduler’s existing shared-page accounting.

The arm order and rates come from the reconciled round export. The group-level residency, audit counts and the B4 divergence signature come from the supplied 0991023 two-machine run report. The reconciliation export contains no per-round occupancy trace.
