# H100 TP4 serving and joint qualification

Four H100 SXM GPUs, vLLM `6b013f57739fd3d7d3d009921b5391b27825cc49`, `thinkingmachines/TML-d24-varloop-research` revision `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`. BF16, three passes, independent per-pass KV, asynchronous scheduling and chunked prefill. Maximum context 4,608, token budget 512, maximum 128 requests. Prefix caching, global batch invariance, speculation and PD were off.

| Services | Configuration |
|---|---|
| S | Standalone `ceeaf2d`, fixed KV, no TP padding |
| JF / JM | Combined tree `f17eee10bf7dde5c65ec7e4da52d2e3f2c74d92d` with #268 `546c7cf`, #257 `45f3b47` and `ceeaf2d`. Padding stays on. F uses fixed KV and M uses 90% memory. |
| UF / UM | Unmodified Plugin2 `7085121` with corresponding KV budget |
| N | Native greedy reference only |

[Formal windows](serving-windows.csv) · [Pair estimates](pairs.csv) · [Full comparison](comparison.csv) · [Resources](resources.csv)

A and B suffixes mean BI BMM off and on. Each service ran three rounds per workload. Take the median per launch, compute each paired percentage change, then take the median of two pairs. The standalone and joint toggles isolate the BMM option within each configuration. Comparisons to unmodified Plugin2 measure the whole deployment.

| Output tok/s change | S toggle | JF toggle | JM toggle | JF vs UF | JM vs UM |
|---|---:|---:|---:|---:|---:|
| Mixed C8 | −2.0% | +2.6% | 0.0% | +64.9% | +66.4% |
| Azure C64 | −2.7% | +2.1% | +2.0% | +45.1% | +70.7% |
| Dynamic C64 | +0.4% | −3.5% | +0.8% | +133.7% | +139.4% |
| Dynamic C128 | −8.8% | −9.5% | +64.5% / −41.6% by pair | +85.4% | +55.2% |

All 192 HTTP streaming windows are retained. They contain 12,672 requests and 406,256 output tokens with zero failures. The 36 legacy-reader windows and 28 diagnostics are outside these totals. ITL was resolvable for 12,546 requests, including only 2/128 in the first JF2B C128 window. No interpolation. Combined throughput rose and P95 completion latency fell in 16/16 paired comparisons. At 90% memory, Dynamic C64 P95 TTFT increased 34 ms and Dynamic C128 P99 ITL rose from 208 to 602 ms.

## Joint checks

- [Greedy smoke](greedy.csv) matched across 20 services. Each hash covers the compact JSON array of 128 generated token IDs.
- [Same-BMM snapshots](snapshot-checks.csv) matched across S and JF on eight rank comparisons. [Coverage](snapshot-coverage.csv) retains unmatched t0/t2 geometry. The t6/t8 controls had zero differences across 3,780 checks per rank record. Physical slots could differ across processes.
- [Toggling BMM](across-bmm-states.csv) changed logits under forced history. The fixed-history first choices stayed unchanged. [Cancellation](lifecycle.csv) covered one abort per JF arm, seven releases each, zero outstanding receipts or placeholders on release, and reuse on all ranks.
- [GSM8K smoke](quality.csv) scored 5/10 off and 4/10 on. All generations reached the cap. The small truncated sample cannot establish accuracy equivalence.
- RTX 3080 joint checks passed [15/15 TP2](../rtx3080/qualification-2.json) and [22/22 TP4](../rtx3080/qualification-4.json) checks. [Tree identifiers](../rtx3080/patch-trees.txt) record each integration step.

The [targeted follow-up](../c128/FINAL-REPORT.md) used a different experimental configuration and stays separate.
