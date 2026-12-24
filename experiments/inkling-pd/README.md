# Inkling-2 Mini VarLoop prefill/decode disaggregation

> **Review #261 against main** · [Current NIXL implementation, H100 results and reproduction](nixl-main/README.md) · [Review threads and code links](nixl-main/261-REVIEW.md). Everything below records the earlier file-based implementation.

This evidence accompanies [RFC #238 §3.6](https://github.com/InferMatrixLab/vllm-rlt/issues/238) and the [feature head](https://github.com/NEMOyota/vllm-rlt/tree/047723a5d499191e5bb2c9ca22dc0b9a1dc6e58e). Prefill finishes three passes and samples the first token. Decode restores the prompt frontier from per-pass attention KV and Short Conv state and consumes that sampled token. The tmpfs backend transfers rank-local Safetensors. The NIXL backend uses vLLM's GPU pull connector with producer receipts and managed page lifetimes. [Design](PD-DESIGN.md) · [Single-request example](../../examples/inkling_pd/README.md)

| Campaign | Coverage | Result to read first |
| --- | --- | --- |
| 4 × RTX 3080 20 GB | Five deployments, nine workloads, six additional RLT repeat windows | For short C8, RLT tmpfs TP2+TP2 delivered 92.45 output tok/s and native offloading delivered 93.27. The clients and prefix-cache settings differed. |
| 2 × H100 SXM 80 GB | Four arms, 48 windows, 1,536 requests, 393,216 output tokens, zero request failures | For 4096/128 at C8, RLT tmpfs reached 88.32 tok/s, RLT NIXL 95.74 (+8.4%), and native NIXL 129.86. RLT's median client P-first to D-first interval fell from 1.921 s to 1.464 s. This interval includes queueing and compute. |

On RTX 3080, single-request controls matched 768/768 state comparisons and 20/20 full logits. C8 rank-local transfers matched 1,536/1,536 comparisons; free generation matched 32/39 sequences. On H100, all 60 microbenchmark READs matched, and requests 1 and 4 each matched all 13,762,560 transferred BF16 words. Matched replay remained 0/3. True READ-overlapping cancellation, a post-registration successor READ and four-GPU NIXL still lack device qualification.

[Benchmark report](BENCHMARK-REPORT.md) · [Correctness report](CORRECTNESS-REPORT.md) · [Transport report](TRANSPORT-REPORT.md) · [Reproduction](REPRODUCE.md) · [Version manifest](VERSION-MANIFEST.json) · [Evidence index](EVIDENCE-INDEX.csv) · [Missing data](evidence/MISSING-DATA.md)

![H100 throughput by workload and concurrency](figures/h100-throughput.png)

[RTX 3080 throughput](figures/rtx-throughput.png) · [RTX 3080 PD comparison](figures/rtx-pd.png) · [H100 latency](figures/h100-latency.png) · [H100 handoff](figures/h100-handoff.png) · [Throughput relative to native PD](figures/native-ratio.png) · [Data tables](data)
