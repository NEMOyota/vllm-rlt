# Earlier #294 prototypes · who gets to make progress?

[Current submissions](reports/STATUS.md) · [W1–W7](reports/W1-W7.md) · [Draft #294](https://github.com/InferMatrixLab/vllm-rlt/pull/294)

> **Earlier #294 prototypes.** See [Study 03](QUALIFICATION.md) for a new native control, the full fixed-depth W1–W7 matrix and the [standalone #294 checks](PR4-LOCAL.md). The numbers below remain tied to the original builds and services.

[Wiki](README.md) · [Joint measurements](JOINT.md) · [F/G1 retest](RETEST.md) · [Limits](LIMITATIONS.md) · [Per-request timing](data/comparison/queue-timings.csv)

**Sharing helped the short request that arrived during a long prefill.** At 3,072 KV blocks, its median wait fell by 176 ms versus running-first. The same request waited 29 ms longer with sharing at 1,536 blocks. For a queue of eleven long requests, F or G1 served the short requests considerably sooner than either running-first policy.

## Which comparisons isolate a change?

| Contrast | Difference under test | What the client can observe |
|---|---|---|
| F → G1 | The final eligible prefill can submit the first Decode Prelude while the sampling reply is in flight. Core waits for that reply. | Gap from token 1 to 2 and time to token 8. |
| G1 → G2 | FCFS gives admitted requests priority. Only admitted requests age into that priority. Both settings use lookahead. | Later arrivals may wait while long requests finish. Study 01 only, wherever G1 ran. |
| **G2 → G3** | **The same build and running-first policy, with bounded prefill sharing enabled.** | Which waiting prompts get earlier output, and at what cost to running work? |
| F → G3 | All three scheduling changes together. | Total effect over the default scheduling baseline. |

G3 considers up to two complete prompts at the waiting queue head when a running prefill fills the budget. Sharing can use at most half of the available prefill tokens. It preserves decode reservations and leaves progress for the running slice. An estimate charges future decode work against spare chunk capacity. Failed reservations revert to the original packing. These constraints limit interference. They do not bound wall-clock waiting time.

A is native vLLM. F combines [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257), [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) and [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) at the [tested revisions](METHODS.md#builds). G1, G2 and G3 use the same scheduling tree and select `lookahead`, `running_first` and `shared_prefill`, respectively. All three inherit F's execution settings. Study 02 reran **F and G1 only**.

## Staggered arrivals at 3,072 blocks

Four 4,096-token requests started at offsets 0, 4, 8 and 12 ms. Three 128-token requests followed at 370, 1,350 and 2,450 ms. Each row below follows one **specific** short request across the three windows. Times are measured from its own submission.

| Arrival | Order | Native TTFT | F TTFT | G2 TTFT | G3 TTFT | G2 → G3 first gap | G2 → G3 time to token 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| 370 ms | Main | 1,813.55 | 150.83 | 457.08 | **280.93** | 6.78 → 24.76 | 506.57 → **454.50** |
| 370 ms | Reverse | 1,816.59 | 140.33 | 452.84 | **278.47** | 7.20 → 25.14 | 502.32 → **454.34** |
| 1,350 ms | Main | 833.81 | 23.43 | 24.45 | 24.80 | 5.64 → 5.01 | 64.83 → 63.60 |
| 1,350 ms | Reverse | 836.86 | 25.28 | 24.56 | 25.28 | 5.92 → 5.35 | 63.83 → 64.05 |
| 2,450 ms | Main | 23.87 | 25.21 | 28.01 | 25.64 | 6.79 → 6.50 | 67.51 → 65.03 |
| 2,450 ms | Reverse | 23.73 | 25.53 | 23.43 | 25.83 | 6.75 → 5.75 | 66.72 → 66.10 |

**Most of the benefit came from the first arrival.** The median of the three window-level short TTFT P95 values fell from **414.37 to 255.43 ms** in main and from **410.02 to 253.32 ms** in reverse. The time to token 8 P95 fell from 462.67 to 415.60 ms and from 458.76 to 415.44 ms. The first gap grew from 6.77 to 22.89 ms in main. A short prompt can start earlier and then wait for another batch. F still had the lowest TTFT among F, G2 and G3.

Long-request E2E P95 moved from 956.55 to 950.55 ms in main and 951.99 to 949.62 ms in reverse. Throughput was about 56 tok/s across these services. The 2,450 ms arrival schedule sets a floor on wall time, which limits what this trace can tell us about peak throughput.

![Study 01 queue measurements. Colors in the absolute columns compare to native. The last columns isolate sharing and total scheduler gains.](charts/08-fairness.png)

<details>
<summary>Reverse order with new service processes</summary>

![G3, G2, F and A were restarted. G1 was absent.](charts/16-reverse-fairness.png)

</details>

## When sharing was insufficient

At 1,536 blocks, the 370 ms arrival waited 452.44 ms on G2 and **481.70 ms** on G3. Short TTFT P95 for the staggered trace grew from 409.87 to 436.22 ms. Token 8 also arrived later. This comparison has one service order.

For the backlog trace, eleven 4,096-token prompts arrived before five 128-token prompts, one request every 4 ms. All responses had a 16-token budget. The following are **Study 01, 1,536 blocks**.

| Configuration | Short TTFT P95 | First gap P95 | Short time to #8 P95 | Long E2E P95 | Output tok/s |
|---|---:|---:|---:|---:|---:|
| Native vLLM | 6,004.58 | 18.73 | 6,062.78 | 6,096.53 | 41.46 |
| F | **277.00** | 60.26 | **504.67** | 2,751.47 | 91.13 |
| G1 | 422.47 | 36.82 | 608.43 | 2,465.41 | 101.37 |
| G2 | 2,193.87 | 21.92 | 2,248.04 | **2,283.04** | **108.48** |
| G3 | 2,218.69 | **20.76** | 2,272.95 | 2,307.34 | 107.38 |

G3 beats native on short TTFT here, yet waits **1,942 ms longer than F** for the first token. G3 gained 17.8% throughput over F and shortened long E2E P95 by 16.1%. A native-only comparison would hide the cost to short requests. At 3,072 blocks, G3 and G2 were close on this trace, with short TTFT P95 of 2,196.28 and 2,206.44 ms. The absolute values also show how much changing KV capacity can change the schedule.

![Tight KV in the joint study](charts/09-tight-kv.png)

## What repeated with lookahead alone?

Study 02 isolates F → G1. These rows give the main and reversed service orders separately. Positive percentages in the plots mean an improvement. All times below are P95 in ms.

| Case | Metric | F → G1, forward | F → G1, reverse |
|---|---|---:|---:|
| Fixed C8 | First gap | 54.49 → 27.93 | 50.06 → 26.54 |
| Variable C8 | First gap | 51.35 → 27.01 | 50.93 → 26.55 |
| Backlog, 3,072 blocks | Short TTFT | 2,074.42 → 1,796.96 | 2,050.27 → 1,792.99 |
| Backlog, 3,072 blocks | Short time to #8 | 2,364.63 → 2,063.21 | 2,340.96 → 2,058.26 |
| Backlog, 1,536 blocks | Short TTFT | 339.40 → 261.62 | 340.79 → 268.05 |
| Backlog, 1,536 blocks | Short time to #8 | 575.21 → 482.86 | 577.59 → 484.16 |
| Backlog, 1,536 blocks | Long E2E | 2,732.22 → 2,576.95 | 2,747.11 → 2,463.98 |
| Mixed C8 | Short TTFT | 189.23 → **370.04** | 179.70 → **264.02** |
| Mixed C8 | Short time to #8 | 420.99 → **448.93** | 408.36 → **424.58** |

The tight backlog result changed direction from Study 01. On Mixed C8 the opposite happened. The joint study improved short TTFT P95 from 269.92 to 182.98 ms with G1. The retest had only three short prompts per window and the client submission order matched for just 3 of 18 short pairs. We cannot infer the internal queue order from client timestamps.

![Lookahead retest on mixed requests and arrival traces](charts/10-pair-queues.png)

<details>
<summary>Tight KV retest and early-token detail</summary>

![Tight KV retest](charts/11-pair-tight.png)

![First eight output tokens](charts/13-pair-early.png)

</details>

## Evidence and bounds

- [Input manifest](data/tp2/requests.csv) and [2,532 redacted timing rows](data/comparison/queue-timings.csv) cover Mixed C8 plus four arrival traces. Join on workload, repetition and local request ordinal. Ordinals and repetitions are zero-based. The arrival in the 370 ms example is request 4 in `arrivals`.
- Short means at most 256 input tokens. First gap spans tokens 1→2. Time to #8 includes TTFT and all seven intervals. Percentiles are computed independently. Subtracting two P95s does not give another percentile.
- [Matched comparisons](data/comparison/scheduling.csv) and [common eligible requests](data/retest/early-common.csv) allow checking coverage. Of 1,775 common short pairs, 1,258 had a shorter first gap with G1. The short first-gap P95 improved in 72 of 78 eligible window pairs.
- No measured service registered a preemption increment. These finite traces show client-visible waiting, streaming and completion costs. They cannot prove a scheduler-level cause, a bound on starvation, or a production service-level guarantee.
