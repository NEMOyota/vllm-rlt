# PR #292 · Async loop passes on two H100 SXMs

[PR #292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) · [Reproduce or check offline](REPRODUCE.md) · [All HTTP metrics](OBSERVATIONS.md) · [Raw archives](raw/) · [Checksums](SHA256SUMS.txt)

I compared [main at 22e334e](https://github.com/InferMatrixLab/vllm-rlt/tree/22e334ebfae753d77e1c81b03bc8cc7e4c4234ca) (A) with [2bd0eb4](https://github.com/NEMOyota/vllm-rlt/tree/2bd0eb4fee4a6103b6cabc6aaabb42cf54fafcd5) (B) on Inkling-2 Mini VarLoop. Both used the same checkpoint, three Core passes, independent KV, TP2 and the default executor selection. This is a standalone test of the three commits in #292.

**At C1, B delivered 32.28% and 25.29% more tokens per second.** TPOT p95 fell 26.44% and 20.92%, respectively. Both pairs cleared the [C1 target](out/contract.json). The Variable C8 control missed both limits in the first pair, and JIT activity disqualified the reverse C128 pair from warmed comparisons.

**Precision matters here.** The [tensor checks](out/tensor-checks.json) found BF16 hidden states and populated KV, with finite FP32 logits. Each rank had 822,881,280 BF16 and 245,288 FP32 named parameter elements, plus [20 NVFP4 and four MXFP8 expert layers](out/diag-B/humming-0.json) packed into INT32 tensors. The run cannot serve as an all-BF16 weight comparison.

## What changed for clients

Four fresh services ran in A1, B1, B2, A2 order. Each ran all four workloads after warmup, completing 704/704 requests and 17,732 output tokens in total. The two pairs are B1 vs A1 and B2 vs A2. The [window data](out/windows.csv) and [paired changes](out/pairs.csv) include all 16 windows. The earlier attempt stopped during B1 warmup. Its completed A1 observations and original settings are separate in [the portable archive](raw/review.tgz).

![Two independent pairs per workload, with HTTP latencies and throughput](PR292-paired.png)

- **Mixed C8.** Median TTFT fell about 48% and throughput rose 10.00% and 8.48%, while median TPOT increased 60% and 34%. The 4,096/128 request finished last in all four blocks. It completed sooner in B, shortening the window while individual streams could still run slower.
- **Variable C8.** In the first pair, throughput fell 3.75% and ITL p95 rose from 15.37 to 26.68 ms. The second pair gained 0.76% and ITL p95 fell from 15.21 to 13.09 ms. All [gaps over 20 ms](out/variable-itl.csv) overlapped another request's submit-to-first-token interval. The HTTP events alone cannot identify which worker operation caused the wait.
- **Dynamic C128.** The first pair lost 0.83% throughput. TPOT p95 rose 9.66% and ITL p95 rose 11.79%. Both reverse windows logged [relative-decode-combine JIT events](out/jit-during-window.csv). B2 logged splits 2 and 12 per rank and A2 logged 15. I kept the 15.19% loss separate because the logs cannot isolate compilation or cache-loading costs. Three grouped-ID streams were excluded from ITL only.

## Where C1 saved time

In [independent counter runs](out/verification.json) both builds scheduled 640 steps. The engine issued 1,280 broadcasts on A and 640 fused broadcasts on B. Both B ranks replayed 381/381 eligible decode Core passes. The combined input and attention preparation call count fell from 1,280 to 518 per rank.

[Aligned timeline](out/timeline.png) · [Per-phase measurements](out/profile.csv) · [Rank offsets](rank-skew.csv) · [A traces](raw/ops-A.tar.xz) · [B traces](raw/ops-B.tar.xz)

![C1 CPU, runtime and both GPU tracks with a three-token decode zoom](out/timeline.png)

The isolated ops-only traces cover the first scheduler dispatch through the last receipt, split at the first token commit. The zoom starts at output 33. CPU and GPU intervals overlap. The trace measures execution under profiling, separate from the client rates above.

Decode wall time fell from 1,302.21 to 1,002.25 ms with unchanged kernel and graph launch counts. Median rank 0 entry lag at the one-shot all-reduce fell from 2,136 to 751 µs. Rank 1 spent 265.43 vs 105.88 ms in 127 such kernels, with median absolute end offsets under 1 µs in both builds. This points to less peer waiting. Time when both GPUs were idle rose from 49.88 to 67.37 ms, and host sync time rose from 10.06 to 76.47 ms.

## Correctness, footprint and fault handling

- [Token IDs](out/tokens.json) matched across all C1 and C8 comparisons. C128 differed on 7/128 and 8/128 cross-build pairs, versus 8/128 in each same-build repeat. There was no first fork unique to A vs B that repeated stably. All 14 [forced-prefix targets](out/logit-comparison.json) matched exactly on both ranks. Concurrent replays reproduced both histories in 7/14 cases and matched the full [ordered geometry](out/normalized-logit-geometry.csv) in none. Argmax differed for indices 60 and 81 within those seven. A fixed prompt turns prior decode tokens into prefill, so the original concurrent forks remain unexplained.
- [Resources](out/resources.csv) show 90 FULL and 70 PIECEWISE entries per rank with 3,072 blocks. PyTorch peaks were 12.55–12.56 GiB allocated and 13.01–13.02 GiB reserved. Peak observed KV occupancy was 2,910 / 2,892 / 2,796 / 2,796 blocks. Requests, live worker rows and occupied blocks all drained to zero.
- [Rank 1 injection](out/fail-B/fail-stop.json) produced a [SystemExit](out/fail-B/system-exit-1.json) and an in-stream error after HTTP 200. The API parent exited 0 in 14.76 s with no GPU processes left. The [engine log](out/fail-B/engine.log) records SIGKILL for a remaining worker. Both builds emitted resource-tracker warnings on shutdown. The final shared-memory check found no remaining `psm_*` objects.
- [Pre-commit](cpu/precommit.txt) recorded 1,055 CPU passes and 231 skips. The [focused selection](cpu/relevant.txt) had 433 passes and 26 GPU-only skips. [Mypy](cpu/mypy.txt) checked 37 files. GPU measurements here cover only Inkling TP2.
