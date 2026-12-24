# Inkling 1P1D · evidence for [#261](https://github.com/InferMatrixLab/vllm-rlt/pull/261)

[Review by thread](261-REVIEW.md) · [Changes on main](https://github.com/NEMOyota/vllm-rlt/compare/22e334ebfae753d77e1c81b03bc8cc7e4c4234ca...df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba) · [Run the checks](REPRODUCE.md) · [Machine-readable results](correctness.json) · [W5, cancellation and output differences](DIAGNOSTICS.md)

I measured whether isolating decode helps once a service is streaming, and how closely loop-aware handoff tracks native vLLM PD on the same two GPUs. The clearest benefit was **less time between outputs under long-prompt contention**. When total throughput or the first token matters more, two colocated engines were often a better choice.

## Which build ran?

| Evidence | Source and scope |
|---|---|
| Review head | [`df4ce8f`](https://github.com/NEMOyota/vllm-rlt/blob/df4ce8fd6b8f5a4d5a2df0b273333eb983ea64ba/docs/inkling-pd.md) on [`22e334e`](https://github.com/InferMatrixLab/vllm-rlt/blob/22e334ebfae753d77e1c81b03bc8cc7e4c4234ca/docs/testing.md). [Six commits](checks/cpu/commits), [17 changed paths](checks/cpu/diffstat). CPU gates and the two-process DRAM tests ran on this head. |
| H100 measurements | [`59f7df4`](checks/rebase.txt) was the pre-rebase tree. The [kit rebuilder](replay/build.py) verifies each timed runtime file against the rebased `c246299` tree. The profiling run needed a zero-work annotation fix, now included in the reviewed production path. The original benchmark used its own LF parser. Neither the proxy fix nor the example HTTP pool change has been benchmarked on H100. |
| System | [Two H100 80 GB GPUs](checks/topology.txt) ([raw](raw/records/topology.txt.gz)), one TP1 service per GPU, BF16 Inkling-2 Mini VarLoop, full three-pass depth. [Checkpoint hashes](checkpoint.json) · [Package versions](raw/records/software.json) · [Pinned vLLM comparison](checks/source-comparison.txt) · [Commands and observed inventories](launches.json) |

## The deployment trade-off

![W4 throughput and latency for two colocated engines, RLT PD and native PD](figures/w4.png)

W4 used 64 requests at C32 with 4,096 input and 128 output tokens. Moving from **H** to **F** cut TPOT P95 by 71.5%. TTFT P95 rose from 4.49 s to 7.85 s, E2E P95 rose from 8.85 s to 9.23 s and output throughput fell 36.0%. H led F on throughput in 12 of 13 complete workloads. This comparison changes deployment and graph policy together. Use S as the closest native control for F.

[Per-round measurements](raw/windows.csv) · [Cell medians](raw/cells.csv) · [Equal GPU budget](raw/equal-gpu.csv) · [Individual requests](raw/requests.csv) · [One failure](raw/failures.csv)

## Native NIXL controls

| Pair | Configuration | Workloads reaching 95% on throughput | Median throughput vs native | All five metrics | Individual metrics |
|---|---|---:|---:|---:|---:|
| G / A | RLT exact vs native, dense decode widths 1–32 | 12/14 | 96.66% | 2/14 | 39/70 |
| F / S | RLT padding vs native, sparse decode widths 1, 2, 4, 8, 12, 16, 24, 32 | 13/13 | 97.79% | 2/13 | 41/65 |

All four PD arms used P capacities of 128, 256, 384 and 512 tokens. G and F exercised the PD-specific guards around #257. D captured 160 RLT graph entries in G and 40 in F. All five arms had the same 16,384-block limit per GPU. H used both GPUs as independent RLT replicas. [Resource inventory](raw/resources.csv) · [Transport](raw/records/ucx.csv) · [Transfers](raw/transfers.csv) · [Transfer accounting](raw/layout-reconciliation.csv)

![W1 through W7, RLT relative to native using matched graph grids](figures/w1-w7.png)

I applied [RFC #236](https://github.com/InferMatrixLab/vllm-rlt/issues/236)'s 95% screen to each workload's three-window medians. Throughput uses RLT/native, latency uses native/RLT. Only W3 at C1 passed all five metrics on both grids. F reached the TTFT P95 threshold in four cases. On W7 C32 × 256 its TTFT P95 was 480.32 ms vs 374.68 ms on S. F met the throughput threshold on the median in all 13 complete cases, but five had at least one round below the line. W6/W7 use the new frozen public ShareGPT subset. [14 prompt plans](checks/w-inputs.csv) · [W-series ratios](raw/w-comparison.csv) · [Round ratios](raw/individual-rounds.csv) · [Below threshold](raw/below-95.csv)

The primary ledger has 210 W windows and 70 controls, with 16,189 of 16,190 requests completed and 6,303,848 output tokens. I kept the 63/64 result on F's first W5 C8 × 64 round and left that cell unscored. See [the W5 investigation](DIAGNOSTICS.md#w5-round-1), [warmups](raw/warmups.csv), [all window identities](raw/window-index.csv), [26 earlier G windows](raw/extra-g-windows.csv) and [earlier client failures](raw/records/attempts/prior-client-failures.csv).

## Correctness and profiles

- **State and graph isolation.** [16 P/D handoffs](raw/guards/state-check.csv) matched across [1,536 logical owners](raw/guards/owner-digests.csv). The large pool used sampled guard pages across all eight regions. A [separate 513-token probe](checks/life2-canary.json) remapped 66 blocks and checked all 958 other blocks per region in a 1,024-block pool. [Padded rows](raw/guards/row-guards.csv) · [Graph routes](raw/guards/routes.csv)
- **Lifecycle.** [Six of eight device checks passed](raw/lifetime/cases.csv). The corrected H100 probes missed an in-flight poll after cancellation. I verified both abort paths with [real NIXL over host memory](DIAGNOSTICS.md#cancellation-during-a-read). The device versions remain open.
- **Generation.** Matching transported bytes does not guarantee identical logits. [Controlled positions](raw/guards/matched-summary.json) agreed on all 64 top-1 choices per pair. [Free generation](raw/generation.json) includes 17 stable F/S differences and 66 G/A. [Three cases](DIAGNOSTICS.md#first-output-differences) have fixed histories ready for device replay.
- **Single-request profiles.** I kept 40 instrumented requests separate from timing. All [72 worker traces](profiles/trace-validation.json) aligned. [W1 ops](profiles/S-F-W1-ops.png) · [W1 full](profiles/S-F-W1-full.png) · [W3 ops](profiles/S-F-W3-ops.png) · [W3 full](profiles/S-F-W3-full.png) · [Dense control](profiles/A-G-W3-full.png) · [Worker clocks](profiles/worker-clock.csv) · [Phases](profiles/phase.csv) · [Kernels and ops](profiles/kernel-op-top.csv) · [Largest gaps](profiles/largest-gaps.csv). Profiling overhead and cold compilations affect these traces. Use the unprofiled windows for performance claims.

[Raw artifact index](raw/records/archives.csv) · [Trace file ledger](profiles/profile-files.csv) · [Archive checksum](checks/ALL-RAW.txt) · [Published file checksums](SHA256SUMS)
