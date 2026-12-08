# Inkling PD disaggregation — benchmark and validation report

**Status:** historical evidence for the proposed Plugin2 feature; not final upstream qualification. No new experiments were run in preparing this report. All numbers are from `pd-pr-evidence.tar.gz`, whose 47 listed files passed their SHA-256 checks. This verifies the exported package, not an independent re-read of the original GPU archives. The supplied export's validation log reports 36 RLT primary throughput rows, 9 native 3080 rows and all 48 H100 Lite windows matching their source data.

## 1. Environment and methodology

| Item | RTX 3080 campaign | H100 Lite campaign |
| --- | --- | --- |
| Hardware | Four RTX 3080 20 GB, PCIe | Two H100 SXM 80 GB, NV18 |
| RLT production | `c3c96d7` (tmpfs) | `5494912`, harness `6351043` |
| Native reference | vLLM 0.35.0rc0; image digest below; OffloadingConnector | vLLM 0.35.0rc0, source `6b013f5`, NixlConnector |
| Model | Inkling-2 Mini VarLoop, full three passes, independent caches | Same model configuration |
| Execution | BF16, eager, synchronous; RLT prefix cache off, native offloading prefix cache on | BF16, eager, synchronous, prefix cache off across all arms |
| Configured limits | 4,608 max length, 12 sequences, 512 batched tokens, 0.89 memory utilization | Same configured limits |
| Workloads | 128/128, 4096/128, 1024/512; C1/C4/C8 | Same shapes; C4/C8 |
| Windows | 36 primary RLT + 6 RLT repeats + 9 native (51 total) | 48 formal, 2 per arm/cell, 32 requests per window |

The RTX native image is `sha256:3bb3a632f271219a4c16b50a5439f705b214c7f668a1f5e0928e1dd0d4ef41c5`. The exact native VCS revision is not recoverable from that image's supplied logs. H100 uses PyTorch `2.14.0+cu130`, CUDA 13.0 and the frozen model config.json SHA-256 `89650f69a824ff354a3d70476c6eb6e09162ed0f5515d9f6e5f5953a44e87ed7`; a public model repository revision is not independently established by this export. The actual H100 argv contains worker observer extensions and marks the runs unprofiled. The evidence does not establish zero overhead from all observers or production telemetry.

Throughput is actual output tokens divided by client window wall-clock time. H100 cell throughput is the arithmetic mean of the two per-window rates; H100 cell latency percentiles pool the underlying two rounds' samples, as recorded in the supplied comparison CSV. RTX primary windows are single observations. The RLT RTX primary benchmark sends one wave of C requests, while native sends 8 requests at concurrency C and uses different prompt generation. The native RTX offloading reference's TTFT is P's one-token HTTP response time, E2E ends at D's HTTP completion, and TPOT is derived from those timings; no token-by-token ITL exists. RLT E2E uses the streaming last-token boundary. H100 native TTFT exposes D's first token, while RLT exposes P's `T0`. All are service observations; they are not isolated model kernel metrics. Do not infer confidence intervals from one/two windows or merge samples across revisions.

## 2. RTX 3080: deployment strategy and host-mediated PD

Arm labels are local to this campaign:

| Arm | Deployment | GPUs | Effective KV tokens per engine (startup record) |
| --- | --- | ---: | ---: |
| A | RLT colocated TP2 | 2 | 66,314 |
| B | Two independent RLT colocated TP2 instances | 4 | 66,314 each |
| C | RLT colocated TP4 | 4 | 122,666 |
| D | RLT tmpfs PD, P(TP2)+D(TP2) | 4 | 66,314 per role |
| E | Native offloading PD, P(TP2)+D(TP2) | 4 | 66,314 per role |

At C1 the dual-instance control routes a request to only one instance. Equal total GPU count does not imply equal KV pool size or equal utilization. There are 276 requests and no reported failures across the 51 primary/repeat comparison windows; the initial RLT matrix contributes 156, the repeats 48, and the native matrix 72. Additional early/pilot/warmup records are excluded.

### 2.1 Throughput (output tok/s)

| Input/output | Concurrency | Single TP2 | Dual TP2 | Colocated TP4 | RLT tmpfs PD | Native offload PD | RLT/native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C1 | 12.57 | 12.28 | 11.86 | 12.47 | 12.85 | 97.0% |
| 128/128 | C4 | 44.73 | 26.27 | 38.73 | 39.21 | 42.30 | 92.7% |
| 128/128 | C8 | 67.68 | 84.59 | 57.62 | 92.45 | 93.27 | 99.1% |
| 4096/128 | C1 | 11.50 | 11.53 | 10.93 | 11.24 | 11.68 | 96.3% |
| 4096/128 | C4 | 33.67 | 35.14 | 33.57 | 33.12 | 39.05 | 84.8% |
| 4096/128 | C8 | 53.09 | 45.89 | 54.92 | 50.00 | 54.09 | 92.4% |
| 1024/512 | C1 | 12.61 | 12.59 | 12.04 | 12.57 | 12.98 | 96.9% |
| 1024/512 | C4 | 48.34 | 48.16 | 47.87 | 48.03 | 50.08 | 95.9% |
| 1024/512 | C8 | 93.51 | 94.18 | 91.84 | 90.08 | 95.42 | 94.4% |

### 2.2 Same-total-GPU comparisons

| Input/output | Concurrency | D/B | D/C | D/E |
| --- | ---: | ---: | ---: | ---: |
| 128/128 | C1 | 101.5% | 105.1% | 97.0% |
| 128/128 | C4 | 149.3% | 101.3% | 92.7% |
| 128/128 | C8 | 109.3% | 160.4% | 99.1% |
| 4096/128 | C1 | 97.5% | 102.9% | 96.3% |
| 4096/128 | C4 | 94.3% | 98.6% | 84.8% |
| 4096/128 | C8 | 109.0% | 91.0% | 92.4% |
| 1024/512 | C1 | 99.8% | 104.4% | 96.9% |
| 1024/512 | C4 | 99.7% | 100.3% | 95.9% |
| 1024/512 | C8 | 95.6% | 98.1% | 94.4% |

D/B and D/C compare alternative four-GPU deployments, not isolated transport costs. D/E compares end-to-end RLT tmpfs vs native offloading, with different connector, prefix-cache setting and workload/measurement details. The C1/C4 differences in total request count make these configurations particularly weak as strictly matched comparisons.

### 2.3 Repeated C8 windows

| Input/output | Arm | Initial tok/s | Repeat tok/s |
| --- | ---: | ---: | ---: |
| 128/128 | A | 67.68 | 95.21 |
| 128/128 | B | 84.59 | 96.64 |
| 128/128 | D | 92.45 | 93.19 |
| 4096/128 | A | 53.09 | 53.48 |
| 4096/128 | B | 45.89 | 69.40 |
| 4096/128 | D | 50.00 | 49.65 |

The apparent initial advantage of tmpfs PD over dual TP2 at C8 does not persist in the repeats: short C8 is 93.19 vs 96.64 tok/s; long-prefill C8 is 49.65 vs 69.40 tok/s. PD itself is relatively repeatable in the measured short and long cases, but the colocated baseline moves materially. Do not select only the first (slower) dual-instance measurement or average a repeat with an unlike initial measurement without disclosing it.

The native comparison at short C8 is essentially at parity in the RLT repeat (93.19/93.27). Long-prefill C8 is 50.00 then 49.65 vs 54.09. C4 long prefill shows the largest initial native lead, but RLT completes 4 requests while native completes 8 and no strict same-condition repeat is present.

### 2.4 Full primary latency table

All values in ms, expressed as P50/P95. Native E's ITL is unavailable; its TTFT and derived TPOT have the different measurement boundaries noted above. No cross-method latency improvement claim is made solely from these values.

| Input/output | Concurrency | Arm | TTFT P50/P95 | TPOT P50/P95 | ITL P50/P95 | E2E P50/P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C1 | A | 94.5/94.5 | 79.4/79.4 | 78.4/84.4 | 10178.2/10178.2 |
| 128/128 | C1 | B | 93.5/93.5 | 81.4/81.4 | 79.6/85.2 | 10425.4/10425.4 |
| 128/128 | C1 | C | 92.5/92.5 | 84.2/84.2 | 84.2/86.9 | 10791.4/10791.4 |
| 128/128 | C1 | D | 107.9/107.9 | 79.9/79.9 | 78.7/83.9 | 10254.4/10254.4 |
| 128/128 | C1 | E | 92.5/114.0 | 77.6/78.2 | N/A | 9959.4/10021.0 |
| 128/128 | C4 | A | 227.4/228.3 | 88.3/88.3 | 79.8/81.5 | 11439.9/11441.3 |
| 128/128 | C4 | B | 4728.5/9328.8 | 81.4/82.9 | 80.6/85.2 | 15067.8/19484.2 |
| 128/128 | C4 | C | 1604.7/1609.1 | 91.4/91.4 | 82.2/85.6 | 13215.6/13218.1 |
| 128/128 | C4 | D | 993.1/995.6 | 94.8/94.9 | 80.3/83.8 | 13037.3/13039.7 |
| 128/128 | C4 | E | 996.7/1657.3 | 88.1/96.1 | N/A | 11982.0/12976.8 |
| 128/128 | C8 | A | 2483.0/4735.6 | 99.2/116.9 | 81.7/85.0 | 15082.0/15119.7 |
| 128/128 | C8 | B | 889.4/1628.7 | 82.6/82.8 | 82.1/86.1 | 11381.4/12099.4 |
| 128/128 | C8 | C | 3699.1/7113.9 | 110.4/137.5 | 83.6/86.4 | 17722.4/17767.0 |
| 128/128 | C8 | D | 328.0/483.6 | 84.2/84.4 | 82.0/86.2 | 11046.5/11049.7 |
| 128/128 | C8 | E | 242.1/353.6 | 83.4/83.9 | N/A | 10896.9/10944.6 |
| 4096/128 | C1 | A | 1157.6/1157.6 | 78.5/78.5 | 78.5/81.5 | 11128.4/11128.4 |
| 4096/128 | C1 | B | 1147.5/1147.5 | 78.4/78.4 | 78.7/81.1 | 11099.4/11099.4 |
| 4096/128 | C1 | C | 1027.4/1027.4 | 84.1/84.1 | 85.4/89.8 | 11711.2/11711.2 |
| 4096/128 | C1 | D | 1318.7/1318.7 | 78.7/78.7 | 78.1/79.2 | 11309.6/11309.6 |
| 4096/128 | C1 | E | 1075.5/1092.6 | 77.8/78.0 | N/A | 10960.4/10984.5 |
| 4096/128 | C4 | A | 4221.3/5007.6 | 82.7/89.0 | 80.4/106.0 | 14721.6/15154.7 |
| 4096/128 | C4 | B | 2815.4/4194.9 | 89.4/98.2 | 81.9/86.7 | 14217.7/14549.4 |
| 4096/128 | C4 | C | 4093.1/4926.2 | 83.7/89.1 | 80.6/115.4 | 14719.5/15197.1 |
| 4096/128 | C4 | D | 3538.6/4852.2 | 82.5/83.3 | 80.9/89.2 | 14021.4/15261.6 |
| 4096/128 | C4 | E | 1161.4/3875.2 | 82.7/83.7 | N/A | 11605.0/14403.2 |
| 4096/128 | C8 | A | 6984.9/8900.3 | 88.7/112.8 | 81.5/154.7 | 18251.1/19139.0 |
| 4096/128 | C8 | B | 4644.1/10414.1 | 89.6/124.2 | 82.3/117.6 | 17926.7/22193.9 |
| 4096/128 | C8 | C | 6235.1/8026.7 | 89.0/108.7 | 83.3/142.3 | 17540.2/18487.3 |
| 4096/128 | C8 | D | 6393.8/9866.3 | 83.9/85.4 | 81.1/106.5 | 17045.2/20204.3 |
| 4096/128 | C8 | E | 4784.5/8135.9 | 85.3/86.8 | N/A | 15637.1/18624.8 |
| 1024/512 | C1 | A | 288.2/288.2 | 78.9/78.9 | 78.7/79.6 | 40607.2/40607.2 |
| 1024/512 | C1 | B | 317.1/317.1 | 78.9/78.9 | 78.3/82.2 | 40657.0/40657.0 |
| 1024/512 | C1 | C | 252.8/252.8 | 82.7/82.7 | 83.3/84.8 | 42509.1/42509.1 |
| 1024/512 | C1 | D | 410.7/410.7 | 78.8/78.8 | 78.3/80.7 | 40665.5/40665.5 |
| 1024/512 | C1 | E | 316.2/320.0 | 76.6/76.7 | N/A | 39457.2/39510.9 |
| 1024/512 | C4 | A | 915.4/1116.6 | 80.8/81.3 | 80.2/84.6 | 42200.8/42345.6 |
| 1024/512 | C4 | B | 482.3/659.3 | 81.6/82.1 | 81.1/84.6 | 42148.8/42487.9 |
| 1024/512 | C4 | C | 812.3/999.5 | 81.8/82.2 | 81.5/84.2 | 42617.2/42763.6 |
| 1024/512 | C4 | D | 1102.4/1579.9 | 80.3/80.5 | 79.8/82.1 | 42146.3/42530.4 |
| 1024/512 | C4 | E | 397.2/1019.4 | 78.6/79.0 | N/A | 40482.3/41245.9 |
| 1024/512 | C8 | A | 1459.7/2117.4 | 82.1/83.3 | 81.4/84.7 | 43435.2/43764.5 |
| 1024/512 | C8 | B | 922.3/1152.5 | 82.7/83.4 | 82.3/84.4 | 43001.4/43450.5 |
| 1024/512 | C8 | C | 1323.7/1901.9 | 84.0/85.0 | 83.3/87.9 | 44232.3/44563.8 |
| 1024/512 | C8 | D | 2118.2/3164.8 | 82.8/83.0 | 82.2/86.0 | 44421.0/45331.8 |
| 1024/512 | C8 | E | 1247.5/2093.3 | 80.0/80.3 | N/A | 42182.0/42862.0 |

**Source:** [02-RTX3080-PERFORMANCE.md](evidence/02-RTX3080-PERFORMANCE.md), [rtx3080-comparison.csv](data/rtx3080/rtx3080-comparison.csv), [rtx3080-windows.csv](data/rtx3080/rtx3080-windows.csv), [rtx3080-native-launch.txt](evidence/rtx3080-native-launch.txt), [rtx3080-rlt-launch.sh.txt](evidence/rtx3080-rlt-launch.sh.txt), and [3080-engine-excerpts.txt](evidence/3080-engine-excerpts.txt). The original archives are indexed in the supplied evidence package.

## 3. H100: Gate 5 Lite

Arm labels are different from the RTX campaign:

| Arm | Deployment | GPUs |
| --- | --- | ---: |
| A | Single RLT colocated TP1 | 1 |
| B | RLT tmpfs P(TP1)+D(TP1) | 2 |
| C | RLT native NIXL P(TP1)+D(TP1) | 2 |
| D | Native vLLM NIXL P(TP1)+D(TP1), plugin disabled | 2 |

Each role reports 26,901 blocks and 309,126 effective KV tokens. The complete experiment has 48 windows, 1,536 planned/completed requests and 393,216 output tokens, zero failures. Each arm contributes 384 requests across 12 windows; the aggregate includes the non-PD A baseline. No incomplete historical full/extended matrix is included.

### 3.1 Throughput

| Input/output | Concurrency | Single TP1 | RLT tmpfs PD | RLT NIXL PD | Native NIXL PD | NIXL/tmpfs | RLT/native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C4 | 75.57 | 76.23 | 74.03 | 78.20 | -2.9% | 94.7% |
| 128/128 | C8 | 147.69 | 149.18 | 148.73 | 146.94 | -0.3% | 101.2% |
| 4096/128 | C4 | 66.18 | 63.61 | 63.80 | 71.70 | +0.3% | 89.0% |
| 4096/128 | C8 | 109.46 | 88.32 | 95.74 | 129.86 | +8.4% | 73.7% |
| 1024/512 | C4 | 76.78 | 75.62 | 76.42 | 80.11 | +1.1% | 95.4% |
| 1024/512 | C8 | 149.93 | 149.71 | 149.55 | 155.61 | -0.1% | 96.1% |

### 3.2 Per-round throughput, not averaged away

| Input/output | Concurrency | A r1/r2 | B r1/r2 | C r1/r2 | D r1/r2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C4 | 75.15/75.98 | 76.09/76.38 | 73.61/74.44 | 79.03/77.37 |
| 128/128 | C8 | 145.97/149.42 | 149.92/148.44 | 146.09/151.37 | 149.06/144.82 |
| 4096/128 | C4 | 65.97/66.38 | 63.69/63.53 | 62.45/65.15 | 71.28/72.12 |
| 4096/128 | C8 | 107.85/111.07 | 85.70/90.93 | 92.86/98.62 | 129.25/130.47 |
| 1024/512 | C4 | 77.30/76.26 | 75.96/75.28 | 76.21/76.63 | 79.95/80.26 |
| 1024/512 | C8 | 148.73/151.13 | 149.23/150.19 | 150.20/148.90 | 157.28/153.94 |

### 3.3 Full latency table

P50/P95, ms, two rounds pooled as reported.

| Input/output | Concurrency | Arm | TTFT P50/P95 | TPOT P50/P95 | ITL P50/P95 | E2E P50/P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C4 | A | 122.1/140.7 | 52.3/54.2 | 51.9/56.8 | 6756.3/6998.1 |
| 128/128 | C4 | B | 185.8/215.7 | 51.2/51.8 | 50.4/53.4 | 6700.9/6791.4 |
| 128/128 | C4 | C | 188.6/219.9 | 52.7/54.4 | 51.1/59.2 | 6897.7/7107.2 |
| 128/128 | C4 | D | 306.9/366.1 | 48.8/51.0 | 48.2/56.2 | 6509.3/6774.8 |
| 128/128 | C8 | A | 135.7/266.6 | 52.9/55.7 | 52.6/60.1 | 6868.3/7214.9 |
| 128/128 | C8 | B | 196.8/343.1 | 51.8/53.2 | 50.8/56.6 | 6825.3/7058.8 |
| 128/128 | C8 | C | 183.6/267.6 | 52.0/55.0 | 50.6/60.3 | 6797.6/7231.4 |
| 128/128 | C8 | D | 335.6/474.2 | 51.8/54.9 | 50.7/61.1 | 6925.4/7310.8 |
| 4096/128 | C4 | A | 921.0/1968.2 | 51.8/53.4 | 51.6/65.4 | 7555.1/8491.5 |
| 4096/128 | C4 | B | 1027.7/2386.0 | 52.1/54.6 | 50.1/64.1 | 7743.2/9012.4 |
| 4096/128 | C4 | C | 891.3/2312.0 | 51.8/53.3 | 50.7/65.0 | 7544.8/9014.0 |
| 4096/128 | C4 | D | 959.9/1674.1 | 47.2/50.1 | 48.3/57.8 | 6967.2/7746.5 |
| 4096/128 | C8 | A | 1484.6/4247.7 | 56.8/62.4 | 52.8/95.3 | 8923.4/11275.0 |
| 4096/128 | C8 | B | 3218.7/7518.6 | 54.1/59.4 | 48.6/111.8 | 10246.0/14748.0 |
| 4096/128 | C8 | C | 2395.2/6803.8 | 54.0/56.0 | 50.0/102.6 | 9266.7/13735.3 |
| 4096/128 | C8 | D | 1463.6/4713.3 | 47.1/50.2 | 48.4/73.7 | 7107.1/9516.2 |
| 1024/512 | C4 | A | 297.0/513.5 | 51.5/52.6 | 51.1/54.7 | 26646.0/27187.5 |
| 1024/512 | C4 | B | 345.9/744.8 | 51.7/54.0 | 51.0/56.5 | 26891.0/28026.2 |
| 1024/512 | C4 | C | 313.7/552.0 | 51.6/52.9 | 50.6/58.6 | 26692.4/27428.7 |
| 1024/512 | C4 | D | 483.7/673.8 | 49.0/49.8 | 48.3/55.4 | 25515.0/25868.5 |
| 1024/512 | C8 | A | 427.4/1095.2 | 52.3/53.0 | 51.5/58.5 | 27219.7/27999.4 |
| 1024/512 | C8 | B | 384.4/1963.1 | 51.7/52.8 | 50.9/57.9 | 26906.2/28715.4 |
| 1024/512 | C8 | C | 370.7/1101.6 | 52.3/53.6 | 51.4/59.4 | 27218.3/27887.6 |
| 1024/512 | C8 | D | 508.7/1023.6 | 49.7/52.2 | 49.2/59.0 | 26060.6/27218.1 |

### 3.4 GPU sampling

The original comparison CSV contains mean utilization per GPU and peak memory per GPU. These are service-window samples, not kernel-level occupancy or an explanation of the prefill bottleneck. For A, GPU 0 is the colocated instance and the idle GPU is omitted. For B–D, GPU 0/1 are P/D.

| Input/output | Concurrency | Arm | P/D GPU util % (window means) | P/D peak MiB |
| --- | ---: | ---: | ---: | ---: |
| 128/128 | C4 | A | 17.73/— | 73457/— |
| 128/128 | C4 | B | 1.02/17.48 | 72927/72919 |
| 128/128 | C4 | C | 0.49/16.84 | 72925/72919 |
| 128/128 | C4 | D | 1.06/18.50 | 72925/72919 |
| 128/128 | C8 | A | 20.24/— | 72929/— |
| 128/128 | C8 | B | 1.63/20.16 | 72927/72921 |
| 128/128 | C8 | C | 1.09/19.80 | 72925/72919 |
| 128/128 | C8 | D | 1.48/20.15 | 72925/72919 |
| 4096/128 | C4 | A | 27.37/— | 73009/— |
| 4096/128 | C4 | B | 12.67/17.83 | 73009/72921 |
| 4096/128 | C4 | C | 12.82/17.98 | 72963/72921 |
| 4096/128 | C4 | D | 14.23/19.11 | 73453/73449 |
| 4096/128 | C8 | A | 34.35/— | 73013/— |
| 4096/128 | C8 | B | 18.21/18.09 | 73009/72921 |
| 4096/128 | C8 | C | 18.38/18.33 | 72963/72921 |
| 4096/128 | C8 | D | 25.78/20.26 | 72925/72921 |
| 1024/512 | C4 | A | 18.58/— | 73013/— |
| 1024/512 | C4 | B | 1.10/17.72 | 73537/73449 |
| 1024/512 | C4 | C | 0.89/17.81 | 73491/73449 |
| 1024/512 | C4 | D | 0.92/18.70 | 72925/72921 |
| 1024/512 | C8 | A | 20.27/— | 73541/— |
| 1024/512 | C8 | B | 1.97/19.24 | 73009/72921 |
| 1024/512 | C8 | C | 1.91/19.04 | 72971/72921 |
| 1024/512 | C8 | D | 1.85/19.76 | 72925/72921 |

### 3.5 Conclusions

- At long-prefill C8, RLT NIXL is 8.4% faster than RLT tmpfs (95.74 vs 88.32 tok/s) and 73.7% of native NIXL (129.86). The difference from native persists in both measurements.
- Short C8 is 148.73 vs 146.94 tok/s; a ~1% difference with two windows should be treated as near parity, not a robust win.
- Decode-heavy cases achieve 95.4–96.1% of native NIXL throughput. RLT's tmpfs and NIXL throughput is similar in these workloads.
- Both PD stages consume a GPU. The single-GPU A reference is not a same-budget comparison; across these closed-loop settings the results do not establish a general PD scaling advantage.
- C8 long-prefill TTFT P95 is 7.52 / 6.80 / 4.71 seconds for tmpfs / RLT NIXL / native NIXL. E2E P95 is 14.75 / 13.74 / 9.52 seconds. The gap is real at the measured service boundary, but these values alone do not identify a kernel, scheduler or communication root cause.

### 3.6 Separate dual-colocated exploration (one repeat, incomplete)

These seven windows were from an earlier V2 exploration; the arm `B` in that run means two independent RLT colocated instances, not Lite tmpfs B. There were 224 completed requests with zero failures and 63 planned windows not run. Keep the results separate from the 48-window Lite table.

| Input/output | Concurrency | Requests | Output tok/s | TTFT P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 128/128 | C1 | 32 | 19.65 | 91.4 |
| 128/128 | C4 | 32 | 70.69 | 787.0 |
| 128/128 | C8 | 32 | 148.85 | 770.5 |
| 4096/128 | C1 | 32 | 18.26 | 876.2 |
| 4096/128 | C4 | 32 | 66.65 | 3321.8 |
| 4096/128 | C8 | 32 | 117.22 | 8397.0 |
| 1024/512 | C1 | 32 | 19.57 | 211.5 |

**Source:** [03-H100-PERFORMANCE.md](evidence/03-H100-PERFORMANCE.md), [h100-lite-comparison.csv](data/h100/h100-lite-comparison.csv), [h100-lite-windows.csv](data/h100/h100-lite-windows.csv), [h100-launch.json](data/h100/h100-launch.json), [h100-dual-colocated-exploratory.csv](data/h100/h100-dual-colocated-exploratory.csv), [version manifest](VERSION-MANIFEST.json).

## 4. Transport measurements

### 4.1 Isolated NIXL microbenchmark (H100)

| Payload | Formal READs | Warmups | Median µs | Payload / time (GB/s) |
| --- | ---: | ---: | ---: | ---: |
| 4 KiB | 10 | 2 | 64.50 | 0.06 |
| 64 KiB | 10 | 2 | 64.08 | 1.02 |
| 1 MiB | 10 | 2 | 108.69 | 9.65 |
| 8 MiB | 10 | 2 | 88.71 | 94.57 |
| 32 MiB | 10 | 2 | 125.70 | 266.94 |

Five sizes with two warmups and ten formal READs each; all 60 transfers including warmups are byte-exact. Nsight records 60 PtoP operations totaling 516,734,976 bytes, plus 60 one-byte DtoH observations and five CUDA IPC handle-open calls. The NVLink deltas are GPU0 Tx +504,625 KiB and GPU1 Rx +504,624 KiB (idle control: zero). The combination supports CUDA IPC/NVLink data movement in this microbenchmark. These are not per-window wire counters for the formal Lite service experiment.

### 4.2 Real model H100: backend internal costs and client boundary

Medians of 64 requests per backend/cell across the two Lite windows. tmpfs bytes denote the live-tensor payload for a rank export **or** import, not their sum. NIXL bytes denote physical page payload. The operation time columns intentionally retain different measurement scopes. The final two columns are directly comparable as client-observed T0-to-T1 intervals within the RLT protocol, but include dispatch, queueing and D compute. Producer export may precede the observed T0.

| Input/output | Concurrency | tmpfs MiB | NIXL MiB | tmpfs export ms | tmpfs import ms | NIXL READ ms | tmpfs T0→T1 ms | NIXL T0→T1 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C4 | 26.25 | 36.00 | 18.0 | 8.9 | 18.6 | 137.9 | 170.1 |
| 128/128 | C8 | 26.25 | 36.00 | 17.4 | 8.8 | 16.2 | 125.7 | 144.6 |
| 4096/128 | C4 | 290.09 | 300.00 | 215.7 | 48.7 | 17.7 | 295.3 | 272.5 |
| 4096/128 | C8 | 290.09 | 300.00 | 173.4 | 49.9 | 20.1 | 1920.8 | 1463.8 |
| 1024/512 | C4 | 194.09 | 204.00 | 137.6 | 35.0 | 40.3 | 177.3 | 207.8 |
| 1024/512 | C8 | 194.09 | 204.00 | 138.6 | 35.8 | 28.9 | 189.9 | 214.9 |

P95 of the same operation and client-gap distributions (ms; linear quantiles):

| Input/output | Concurrency | Export P95 ms | Import P95 ms | READ P95 ms | tmpfs gap P95 ms | NIXL gap P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/128 | C4 | 19.5 | 10.1 | 38.6 | 169.4 | 211.0 |
| 128/128 | C8 | 19.4 | 9.4 | 39.9 | 206.7 | 345.8 |
| 4096/128 | C4 | 228.1 | 50.6 | 27.2 | 342.1 | 1075.2 |
| 4096/128 | C8 | 227.1 | 53.8 | 24.9 | 3425.4 | 3110.9 |
| 1024/512 | C4 | 143.8 | 37.8 | 59.3 | 217.8 | 341.0 |
| 1024/512 | C8 | 144.6 | 38.7 | 52.0 | 288.1 | 375.7 |

For long-prefill C8, the median T0→T1 interval decreases by 23.8%, while the short and decode-heavy cells do not show a consistent improvement in this interval. The ~290.09 vs 300 MiB payloads and different timer boundaries prevent a defensible pure-transport speedup number. D2H/H2D, serialization, file I/O and registration/handshake substage timings are unavailable.

### 4.3 Native and RLT NIXL telemetry, formal H100 windows

Totals across two windows per cell; duration is **sum of recorded READ durations**, potentially overlapping, not elapsed wall time. RLT C uses D production logs; native D uses Prometheus histogram deltas. Native D's individual READ duration distribution is unavailable.

| Input/output | Concurrency | Reads C / D | Payload C / D GiB | Cumulative READ C / D s |
| --- | ---: | ---: | ---: | ---: |
| 128/128 | C4 | 64 / 64 | 2.25 / 2.25 | 1.275 / 2.927 |
| 128/128 | C8 | 64 / 64 | 2.25 / 2.25 | 1.069 / 3.315 |
| 4096/128 | C4 | 64 / 64 | 18.75 / 18.75 | 1.232 / 3.588 |
| 4096/128 | C8 | 64 / 64 | 18.75 / 18.75 | 1.263 / 3.608 |
| 1024/512 | C4 | 64 / 64 | 12.75 / 12.75 | 2.577 / 4.830 |
| 1024/512 | C8 | 64 / 64 | 12.75 / 12.75 | 2.007 / 4.583 |

Both implementations record the same number of READs and payload in these cells, including 64 READs / 18.75 GiB for long-prefill C8. Differences in cumulative timers cannot establish transport as the cause of the throughput gap.

Independent diagnostics (not averaged with serving windows):

- RLT NIXL 32-token control: 24 MiB / 96 segments per READ, 11.911 and 8.397 ms in two instrumented transfers.
- 513-token diagnostic: 132 MiB / 528 segments, 35.486 ms.
- Round 5 request geometry: 36 MiB, 96 owners, 144 submitted descriptor pairs, 96 segments after contiguous coalescing.
- Native startup smoke evidence: two independent 36 MiB READ observations, 4.45 and 9.847 ms.

### 4.4 RTX tmpfs rank operation durations

Each row groups both ranks' observations within the named tmpfs window; the samples are rank operations, not independent requests. No sums of rank wall times are used as a transfer wall time.

| Window | Operation | Rank samples | Payload median MiB | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024/ 512-C1-r1 | export | 2 | 98.17 | 168.82 | 169.75 |
| 1024/ 512-C1-r1 | import | 2 | 98.17 | 50.52 | 53.85 |
| 1024/ 512-C4-r1 | export | 8 | 98.17 | 165.57 | 195.02 |
| 1024/ 512-C4-r1 | import | 8 | 98.17 | 24.09 | 47.50 |
| 1024/ 512-C8-r1 | export | 16 | 98.17 | 158.92 | 207.25 |
| 1024/ 512-C8-r1 | import | 16 | 98.17 | 24.11 | 46.65 |
| 128/ 128-C1-r1 | export | 2 | 14.25 | 16.39 | 16.82 |
| 128/ 128-C1-r1 | import | 2 | 14.25 | 10.37 | 10.52 |
| 128/ 128-C4-r1 | export | 8 | 14.25 | 17.09 | 76.99 |
| 128/ 128-C4-r1 | import | 8 | 14.25 | 9.17 | 35.78 |
| 128/ 128-C8-r1 | export | 16 | 14.25 | 15.86 | 62.64 |
| 128/ 128-C8-r1 | import | 16 | 14.25 | 9.24 | 10.53 |
| 128/ 128-C8-r2 | export | 16 | 14.25 | 16.49 | 63.39 |
| 128/ 128-C8-r2 | import | 16 | 14.25 | 9.12 | 10.38 |
| 4096/ 128-C1-r1 | export | 2 | 146.17 | 213.26 | 214.40 |
| 4096/ 128-C1-r1 | import | 2 | 146.17 | 31.92 | 32.01 |
| 4096/ 128-C4-r1 | export | 8 | 146.17 | 215.23 | 218.56 |
| 4096/ 128-C4-r1 | import | 8 | 146.17 | 31.21 | 62.18 |
| 4096/ 128-C8-r1 | export | 16 | 146.17 | 219.47 | 256.97 |
| 4096/ 128-C8-r1 | import | 16 | 146.17 | 31.48 | 60.95 |
| 4096/ 128-C8-r2 | export | 16 | 146.17 | 217.57 | 250.62 |
| 4096/ 128-C8-r2 | import | 16 | 146.17 | 31.11 | 55.05 |

**Source:** [04-TRANSPORT-PERFORMANCE.md](TRANSPORT-REPORT.md), [transport-measurements.csv](data/transport/transport-measurements.csv), [transport-microbenchmark.csv](data/transport/transport-microbenchmark.csv), [wire-review.json](data/transport/wire-review.json), [wire-evidence.json](data/transport/wire-evidence.json), [32-telemetry.json](data/transport/32-telemetry.json). Derived six-cell medians and P95 are also provided in [h100-transport-derived.csv](data/transport/h100-transport-derived.csv).

## 5. Correctness and validation

This table separates physical state transfer, model equivalence and lifecycle. Historical observations retain their original revision and status.

| Mechanism | Hardware / revision | Observed evidence | Status |
| --- | --- | --- | --- |
| 32/513-token live-state comparison | RTX tmpfs TP2+TP2, `c3c96d7` | 768/768, both sides and both ranks against colocated | PASS |
| Same-history logits and free sequences | RTX tmpfs, `c3c96d7` | 20/20 full logits including rank copies; two sequences match | PASS |
| Missing/truncated shard | RTX tmpfs, `c3c96d7` | HTTP 400/500; fresh subsequent transfer succeeds | PASS |
| Cancel and reuse | RTX tmpfs, `c3c96d7` | Incomplete ticket rejected, active decode cancellation, queues/KV drained; 12 consecutive reuses | PASS |
| C8 P→D state fidelity | RTX tmpfs, `c3c96d7` | 1,536/1,536 rank-local comparisons | PASS |
| Concurrent free generation and fixed-history argmax | RTX tmpfs, `c3c96d7` | 32/39 sequences; 246/248 decisions per rank | FAIL |
| NIXL direct microbenchmark | H100, `31225cf` | 60/60 bytes exact; IPC/NVLink evidence | PASS |
| Initial hybrid registration | H100, `31225cf` | 96 views share 8 starts, duplicate pointer assumption rejects startup | FAIL |
| Corrected hybrid registration | H100, `952f113` | P and D each 96 views/12 groups/8 regions | PASS |
| 32-token live-state, logits and remapping | H100, `952f113` | 96/96 states, 5/5 logits, free sequence match, 12 remapped page pairs and canary unchanged | PASS |
| Initial 513-token strict reference | H100, `952f113` | Colocated→P 88/96 (8 Short Conv differences); P→D 96/96; 5 logits equal; free generation not run | FAIL |
| Boundary / perturbation suite | H100, prod `952f113`, tool `41594fa` | 14/14, includes 15/16/17, 32, 63/64/65, 511/512/513 and four 513-token controls | PASS |
| Later boundary replay | H100, prod `5494912`, tool `2221a71` | Six pass, 512-token case interrupted | PARTIAL / INTERRUPTED |
| Historical receipt mutation | H100, prod `952f113`, tool `41594fa` | Changed registration generation accepted | FAIL |
| Registration renewal successor READ | H100, `5494912` | No same-P real re-registration and successor READ witness | NOT RUN |
| One-token request | H100, `5494912` | T0 returned; no READ recorded | PASS |
| Real in-flight cancellation | H100, `5494912` | 0/5 attempts hit accepted cancellation while READ remains PROC | BLOCKED |
| C8 selected handoffs | H100, prod `5494912`, tool `0f33d61`, archive `7781f7c` | Requests 1 & 4: each 96 owners, 13,762,560 BF16 words, zero differences | PASS |
| Native-only batch sensitivity | H100, native `6b013f5` | Request 1 same history: two C4 compositions choose 150644, C8 chooses 220, five repeats per configuration | PASS (confounder witness) |
| B2 self-replay | H100 capture `0f33d61`; offline `9757407` | Strict 0/3, 105/105 slot steps; archive-specific semantic rule for two known metadata padding elements gives 3/3 | FAIL strict / PASS scoped offline |
| Three-arm matched geometry | H100, prod `5494912`, tool `0f33d61` | Strict 0/3; independent colocated/PD self-replays unmatched from first step | FAIL; causal attribution INCONCLUSIVE |
| Four-GPU NIXL | H100 TP2+TP2 | No corresponding hardware evidence | NOT RUN |

The native-only token flip proves batch sensitivity can occur without PD. It does not establish that every observed divergence is native or that PD introduced no additional numerical differences. B2's narrowly scoped metadata comparison is not transferable to the three-arm experiment. A failed geometry control cannot be used as a matched-geometry numerical equivalence test.

### CPU checks

| Production / validation snapshot | Existing CPU result |
| --- | --- |
| `c3c96d7` | 539 passed, 200 skipped; mypy 19 source files |
| `31225cf` | 551 passed, 200 skipped; Ruff pass, mypy 20 files |
| `86e1f89` | 560 passed, 200 skipped; Ruff and mypy pass, including worker mypy |
| `5494912` / `8cb97bf` | 566 passed, 200 skipped |

Recorded CPU-copy descriptor replay for logical TP2 passes for both LBNHC and LBHNC layouts; this is not real four-GPU NIXL validation. Skips are not passes. The full regression suite has not been run on a rebased PR branch.

**Source:** [05-CORRECTNESS.md](CORRECTNESS-REPORT.md), [correctness-results.csv](data/correctness/correctness-results.csv) (52 records, including detailed boundary cases), [existing-cpu-lint.txt](evidence/existing-cpu-lint.txt), and the diagnostic JSONs in `data/`. The report aggregates related tests for readability; original records and statuses remain authoritative.

## 6. Reproducibility and provenance

| Snapshot | Use |
| --- | --- |
| [`c3c96d7`](https://github.com/NEMOyota/vllm-rlt/commit/c3c96d71597aedf065a9d7e78355b733b73a7e97) | Historical RTX tmpfs benchmark |
| `31225cf` | First NIXL candidate, historical microbenchmark |
| [`952f113`](https://github.com/NEMOyota/vllm-rlt/commit/952f113) | Hybrid registration and early boundary controls |
| [`5494912`](https://github.com/NEMOyota/vllm-rlt/commit/54949126123abd0bf77f7aa2338062550bb10318) | Latest production snapshot in this bundle |
| `7781f7c` | Round 5 evidence archive |
| [`6351043`](https://github.com/NEMOyota/vllm-rlt/commit/635104387e9fee56ca32a38aca010393075985a4) | Native comparison harness; same production subtree as `5494912` |

Reproduction entry points are the [historical tmpfs example](https://github.com/NEMOyota/vllm-rlt/blob/54949126123abd0bf77f7aa2338062550bb10318/examples/inkling_pd/README.md), [NIXL documentation](https://github.com/NEMOyota/vllm-rlt/blob/54949126123abd0bf77f7aa2338062550bb10318/docs/INKLING-NIXL.md) and the [H100 runner](https://github.com/NEMOyota/vllm-rlt/blob/635104387e9fee56ca32a38aca010393075985a4/examples/inkling_pd/h100/run.py). The Lite run itself used an archived in-situ runner; retain that runner and its request manifests for exact repetition. Source input hashes and archive checksums are in the original evidence package. The supplied extraction does not contain every full request log or raw tensor.

**Public review note:** See the [evidence index](EVIDENCE-INDEX.csv) and [reproduction guide](REPRODUCE.md). Original server paths, private object-store identifiers, GPU UUIDs and any credentials are not required in the public prose. The reports do not claim a complete formal Gate 4, the extended 126/168/384-window performance matrix, or a real NIXL TP2+TP2 run.
