# PR 257 final correctness and lifecycle qualification

**Review recommendation: hold.** The frozen production candidate was 8388958292cc0fad05e630ef9bfb8dc3550108a2, tested on four RTX 3080 20 GiB cards and on CPU. EXP01 and EXP05 still need H100 SXM. Historical RTX 52/56 and H100 TP2 6/6 remain separate. The per-assertion outcomes are in QUALIFICATION-MATRIX.csv.

* Four irregular widths (3, 5, 6, 7) exercised required replay at widths (4, 8, 8, 8), on all ranks at TP2 and TP4, at Prelude, each of three Core passes, and Coda.
* A naturally constrained 100-block pool admitted eight 8-token requests, each requesting 88 output tokens. The calibration observed two scheduler victims at 1 and 57 committed tokens. The first subsequently appeared in 136 required-replay stage records beyond its committed history. Both running and waiting counts and KV usage returned to zero. The public preemption counter did not reflect the observed evictions.
* At temperature 0.85 the original TP2 free-generation test still diverges at indices 7, 14, 6. Turning padding OFF produced the same three first differences. At temperature 0 all three requests matched in both arms. Under an independently launched OFF physical control and ON matched history/geometry, each of two ranks matched all 181 state slices, all 39 full logits vectors and 288 sampler records for each temperature. This supports a bounded non-specificity conclusion for the tested TP2 case.
* CUDA-GDB observed an active BF16 NCCL AllReduce on rank 0 before rank 1 failed metadata binding on the same 3→4 Prelude. All monitored workers exited. GPU memory returned to 15 MiB per device 17.74 s after injection. Fresh service startup took 42.06 s; both ranks replayed exact and padded paths. The Python resource tracker reported one semaphore and three shared-memory objects to clean up at fault shutdown. No forced worker kill was used as evidence.
* The frozen CPU suite passed 569 tests and skipped 200. See EXP07.md for the initial environment failure, mutation test and CI-equivalent rerun.

Raw attempts, rejected startup configurations, traces, ranks and recovery logs persist at the manifest's RTX path. The compact archive contains per-attempt raw SHA256SUMS. Review status and remaining gates are in the matrix and readiness note.

## Natural preemption and recovery

The TP2 2×2×2 natural-preemption comparisons completed at 100 and 3,072 blocks. Each tight configuration had an allocation-driven victim. All roomy controls had zero evictions. In async mode B and C produced identical tokens and 15,129 identical comparable sampled tensors per rank at 100 blocks. At 3,072 blocks both scheduling modes matched all 18,120 sampled tensors per rank.

The sync tight case remains open. Request index 5 first differed at output index 55. On both ranks the fixed-history probes had 2,516 differing arrays even after matching the current step. The traces first changed geometry at zero-based stage 36 (Prelude, six versus eight physical rows). The first sampled numeric difference was on real row 5 at Core depth 1, stage 38. The first sampled mismatch with matching current geometry was at stage 398, after those earlier geometry differences. An identical current layout cannot establish identical upstream state. The first causal operator and whether padding introduces an error remain unresolved. See evidence/EXP02-tp2-natural.json and evidence/EXP02-tp2-sync-first.json.

## Default behavior and prefix caching

The default-disabled candidate matched the upstream control on generated tokens and eight rank/width routing signatures. For both prefix-enabled arms, cold-to-hit comparisons differed even with padding OFF. On each rank, repeating a warm hit matched all 4,094 comparable state arrays within each arm. The first async cancellation trial matched the B/C submission boundary, four survivors and replacement outputs. It proved late-receipt handling, but neither rank assigned the first C replacement the victim's observed slot or page.

## Historical TP4 strict and matched controls

The TP4 forced-preemption replay reproduced strict mismatches with both feature settings. At temperature 0 the first differences were [equal, 12, equal] for both OFF and ON. At temperature 0.85 they were [equal, 14, 6] OFF and [equal, 14, 77] ON. Across all four ranks and both temperatures, the independent OFF physical reference and the ON matched-history resume agreed on the prefill geometry, 181 state slices, 39 full-vocabulary logits vectors and 288 sampler rows per rank. This covers the sampled recovery boundaries. The strict free-generation failures remain in the record.

For the TP4 matched cancellation controls, the original ON attempt retained three completed trials and failed when the client read the historical ready marker during a truncate/write. Publishing this test marker atomically allowed the independent ON rerun to complete. In each of OFF and ON, cancel and natural departure produced the same boundary, three survivor outputs and replacement outputs. The held-history controls matched on all four ranks in their recorded state, logits and recompute geometry. Free asynchronous cancellation still diverged in both arms.

## Executor fail-stop on four GPUs

On TP4, rank 3's binding failure occurred after ranks 0, 1 and 2 submitted the same 3→4 graph. CUDA-GDB sampled an active BF16 NCCL AllReduce on rank 0. All four workers exited, each GPU returned to 15 MiB after 18.30 s, and all four ranks replayed both exact and padded requests after a 42.05 s restart. The resource tracker reported three semaphore and five shared-memory objects at fault shutdown. Device-side kernel sampling covered rank 0; the other healthy peers have graph-submission timestamps.

## Native TP1 and compatibility controls

All eight RTX TP1 reference services completed. For both CUDA Graph and eager execution, the upstream plugin, default candidate and opt-in candidate had identical fixed and greedy outputs. Each matched comparison retained 3,024/3,024 equal state arrays for the physical and logical controls. The native comparison matched 2,880 KV/Short Conv arrays and 12 complete logits vectors. TP padding was disabled in TP1, including explicit opt-in.

The TP2 matched-prefix follow-up used the same eight prefills, with three companions finishing early on C. Both arms observed 512 hits on the first warm wave and 1,024 cumulatively on the second. Five independent greedy sequences also matched cold, warm and after clearing the cache within each arm. Across B/C the cold waves matched all 1,105 comparable sampled arrays per rank; warm and repeated-warm waves each differed on 466 arrays per rank. At stage 16 B dispatched two physical rows (members 4 and 5) and C one row (member 4); row 4 first differed in Prelude at position 128. Later matching the current rows could not restore the earlier history. Prefix-hit state equivalence remains open. See evidence/EXP06-prefix-warm-trajectory.json.

## Async release and actual slot reuse

The second TP2 cancellation wave reached actual slot reuse on both ranks. All 8,064 post-reuse state arrays per rank matched B/C, with no missing or unpaired arrays and no valid canceled output after scheduler acceptance. Both arms released the canceled request with inflight zero and one output placeholder. The independently executable CPU test reproduces the final counter assertion and passes its ordinary-completion control. See EXP05-PLACEHOLDER.md.

## Cross-degree reference

In the separate cross-degree four-physical-row reference, 11/12 TP2 rank-0 full-vocabulary logits exceeded the registered 0.02 relative-L2 tolerance versus TP1 (maximum 0.09170); 10/12 top-1 and all three free greedy sequences agreed. These cross-degree observations have a separate acceptance criterion and do not establish padding specificity.

Cross-degree TP4 vs TP1 exceeded the registered 0.02 relative-L2 bound in 8/12 logits vectors; the maximum was 0.16016. Ten top-1 decisions and all three greedy sequences agreed. Both cross-degree probe waves used four physical rows without dummy-row expansion. A TP reduction-order or backend explanation requires further evidence.

## Four-rank natural pressure

The TP4 Short Conv page holds four tokens (eight on TP2). At a 96-token maximum the 100-block pool failed native admission. The 168-block async calibration admitted the individual request, then evicted one C request after 57 committed tokens; it later entered 149 required graph stages. The eight formal TP4 windows used the original 8/88 plan and a 3,072-block roomy control. Async tight B and C each evicted one request. All free sequences matched and 10,180 sampled arrays per rank agreed at comparable steps; 7,217 were unpaired. In both roomy configurations all 18,120 arrays per rank and every free output agreed. Every wave released all eight requests with no remaining request state or owned pages.

At 168 blocks synchronous B and C experienced no evictions. This run cannot validate synchronous recovery. Its strict free output nevertheless diverged for request 0 at index 68. There were 575 differing later matched-step arrays per rank. Stage 285 first used five versus eight physical rows for the same live request list; the first observed state difference was Prelude position 64, member 1, including layer 0 Short Conv. The first differing snapshot under equal current geometry was at position 80 after different prior geometry. The absence of eviction in this run narrows the diagnosis beyond preemption alone.

### Synchronous TP4 supplement

The 138-block 8/64 probe admitted all eight requests without evicting. A separate 100-block calibration at C8 with 4 prompt and 44 output tokens produced a committed victim and required replay. Four new formal windows (B/C, 100/3,072 blocks) used this frozen plan. These add to the 16 original natural-preemption windows.

In the 100-block formal B and C runs the scheduler evicted request 7 after its first committed output. Both traces preserved its committed prefix and showed resubmission. C then recorded 15 required replay stages beyond the committed history. The strict B/C free comparison differed on requests 2 and 4 at zero-based output indices 36 and 32. The other six matched, including the evicted request. Each rank had 4,589 equal, 2,949 different, and 502 unpaired sampled arrays. The first geometry change at stage 127 used three versus four physical rows. The first observed differing state was at stage 174, Prelude position 16, row 1, with equal current geometry after distinct histories. Rank 0's layer 0 Short Conv snapshot differed on 1,176 of 2,304 values (max absolute difference 0.015625). The strict difference is reproducible evidence in these recorded runs; its causal operator is unresolved.

At 3,072 blocks both 4/44 arms ran without evictions. All eight free outputs and all 8,040 fixed-history arrays per rank agreed, with no unpaired or missing arrays. Within-arm tight versus roomy free generation differed on members 0 and 4 in B, and members 0 and 2 in C. This comparison keeps memory-pressure effects distinct from the tight B/C comparison.

Both original nemo-server services returned to their original endpoints. Health and a real two-token completion succeeded on ports 32769 and 32777 at 17:18 Beijing time. The final candidate CPU regression after the GPU supplement returned 569 passed and 200 skipped. The two H100 gates remain blocked because the previous endpoint refused the connection. The accepted H100 performance data were not rerun.
