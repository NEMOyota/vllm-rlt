# Independent optimization experiments

Each row has its own baseline, workload and output check. Some experiments compare two switches or a legacy guard in a single checkout. Those rows list the same measured SHA on both sides. Throughput and latency are different outcomes. Each study stands on its own. [Full revisions, configuration, results and evidence levels](incremental-optimization-results.csv)

| Experiment | NPU or host | Outcome | Original evidence |
| --- | --- | --- | --- |
| Resident capacity | 910B3 | target output tok/s: +79.26% (6/6 formal) | [reconciled per-round export](sources/resident-reconciliation.txt) |
| Resident capacity | 910B3 | primer-inclusive output tok/s: +74.80% (6/6 formal) | [reconciled per-round export](sources/resident-reconciliation.txt) |
| Resident capacity | 910B4 | target output tok/s: +85.40% (6/6 diagnostic) | [reconciled per-round export](sources/resident-reconciliation.txt) |
| Resident capacity | 910B4 | primer-inclusive output tok/s: +80.88% (6/6 diagnostic) | [reconciled per-round export](sources/resident-reconciliation.txt) |
| Multi-request FIA | 910B3 | arm TTFT P50 ms: -51.92% from displayed arm medians (3/3 equal outputs) | [reported arm medians](sources/multi-request.md) |
| Multi-request FIA mixed | 910B3 | prefill attention calls: −66.67% (DIAGNOSTIC, 3/3 differ at target 1 position 1, 120→126) | [historical report](sources/multi-request.md) |
| Multi-request FIA | 910B4 | arm TTFT P50 ms: -52.80% from displayed arm medians (3/3 equal outputs) | [reported arm medians](sources/multi-request.md) |
| Multi-request FIA mixed | 910B4 | prefill attention calls: −66.67% (DIAGNOSTIC, 3/3 differ at target 1 position 1, 120→126) | [historical report](sources/multi-request.md) |
| Single-request FIA | 910B3 | target TTFT: −19.11% (PASS, four HIT pairs) | [reported paired median](sources/single-fia.md) |
| Single-request FIA | 910B4 | target TTFT: −20.26% (PASS, four HIT pairs) | [reported paired median](sources/single-fia.md) |
| Single-request FIA | 910B3 | target TTFT: −20.42% (PASS, four HIT pairs) | [reported paired median](sources/single-fia.md) |
| Single-request FIA | 910B4 | target TTFT: −21.20% (PASS, four HIT pairs) | [reported paired median](sources/single-fia.md) |
| Full tail | 910B3 | TTFT, two same-card rounds: −23.81%, −17.18% (PASS both pairs) | [reported per-round changes](sources/full-tail.md) |
| Short primer | 910B3 | primer wall time: −30.73%, −15.08% (PASS both pairs) | [reported per-round changes](sources/primer.md) |
| Full tail | 910B4 | TTFT, two same-card rounds: −17.76%, −17.45% (PASS both pairs) | [reported per-round changes](sources/full-tail.md) |
| Short primer | 910B4 | primer wall time: −26.22%, −25.72% (PASS both pairs) | [reported per-round changes](sources/primer.md) |
| Generated KV reuse | 910B3 | second-turn TTFT ms: −47.07% (B/C equal; overall DIAGNOSTIC including OFF) | [reported arm summaries and paired change](sources/generated.md) |
| Cold-leaf eviction | 910B3 | revisit TTFT ms: −6.53%, +3.50% (PASS both rounds) | [reported per-round values](sources/leaf.md) |
| Long cold-leaf revisit | 910B3 | revisit TTFT: −80.27% (reported PASS; worker-level verdicts unavailable) | [historical summary only](sources/long-leaf.md) |
| Generated KV reuse | 910B4 | second-turn TTFT ms: −48.70% (B/C equal; overall DIAGNOSTIC including OFF) | [reported arm summaries and paired change](sources/generated.md) |
| Cold-leaf eviction | 910B4 | revisit TTFT ms: −4.28%, +6.69% (PASS both rounds) | [reported per-round values](sources/leaf.md) |
| Long cold-leaf revisit | 910B4 | revisit TTFT: −78.79% (reported PASS; worker-level verdicts unavailable) | [historical summary only](sources/long-leaf.md) |
| Incremental hash | 910B3 | target output tok/s: +7.91% (PASS complete outputs) | [single timed comparison](sources/hash.md) |
| Incremental hash | 910B4 | target output tok/s: −4.63% (PASS complete outputs) | [single timed comparison](sources/hash.md) |
| Incremental hash | 910B3 | target output tok/s: +0.15% (PASS complete outputs) | [single timed comparison](sources/hash.md) |
| Incremental hash | 910B4 | target output tok/s: −0.16% (PASS complete outputs) | [single timed comparison](sources/hash.md) |
| Incremental hash | B3/B4 historical report | hashes: −77.92% (PASS in the reported W4 comparisons) | [reported stage subtotal; excludes other entry points](sources/hash.md) |
| Incremental hash | CPU | publication wall ms: 38.80× speedup (PASS, 2101248/8192 hashes) | [machine-readable timing + counts](sources/cpu-hash-summary.json) |
| Short-output hash control | CPU | publication hashes: −72.41% (host-only control; NPU timing unavailable) | [both host count JSONs archived](sources/p109-dense-host-7bf4733.json) |

The earlier 131k CPU table quoted 51.39× in a draft. The pinned, archived median wall times give 2166.964199 / 55.843356 = 38.80×. CPU and dense-host data are included. The 4096/4 NPU rate comparison and raw W3-like long-leaf pairs are outstanding. The medium-pressure results include runs where leaf eviction was slower.

The leaf algorithm comes from HowardYangAI’s [#217](https://github.com/InferMatrixLab/vllm-rlt/pull/217), with Ouro integration and validation by NEMOyota. The incremental hashing work draws on vLLM block hashing and [Dory #190](https://github.com/InferMatrixLab/vllm-rlt/pull/190).
