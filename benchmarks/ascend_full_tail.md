# Full prompt tail publication on Ascend

The parent checkout is `15944c59adc68adda2d94a7c0e910206660f3abe`. The
prompt-only change originated in `6a7f2ed`, an ancestor of `06bea11`.
`KVCacheManager.publish_prefix` indexes complete prompt pages up to the
scheduler's processed extent. Each new entry needs a contiguous written prefix
at every KV depth and layer. Publication with an event waits for completion
and checks the allocation identity. Inside `lookup_prefix`,
`_prefix_keys(tokens[:-1])` hashes only the target tokens preceding its last token. Callers pass the **full** target to `lookup_prefix`. An identical
3072-token target can hit 3056 tokens. A longer target can hit all 3072.

## Two paired rounds

Run in the original CANN 9.0.0 environment with two idle cards on each server.
Select both cards in the parent environment and choose a new result directory.
The rounds start in parallel. Card 0 runs A then B, while card 1 runs B then A.
Each arm has a fresh process and engine and sees only its assigned card as
`npu:0`. Each card runs two timed targets, for four targets per server.
Both arms execute the candidate checkout. The A worker caps the publication
extent at the historical limit for every publish, including warmup. B uses the
production extent. Both execute the same lookup and Paged FIA strategy.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f /models/config.json ]; then MODEL=/models; else MODEL=/models/Ouro-1.4B; fi
OUT="$PWD/results/p106-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
python -m benchmarks.ascend_full_tail --checkpoint "$MODEL" --out "$OUT"
```

Seed 797543261, original W3 input generator, native BF16, greedy, four loops,
`allow_hf32=False`, 16-token pages, 2112 physical blocks, one resident and a
256-row prefill budget. Each worker runs a separate-seed full W3 warm donor
(4096 input, one output), warm target (4096/128), the measured cold primer
(3072/1), then the measured target (4096/128). The measured primer is exactly
the first 3072 tokens of that target in both arms.

| Expected measurement | A | B |
|---|---:|---:|
| Primer hit tokens | 0 | 0 |
| Primer pages published and target pages borrowed | 191 | 192 |
| Target hit tokens | 3056 | 3072 |
| Target shared physical blocks over four depths | 764 | 768 |
| Scheduled target prefill rows | 1040 | 1024 |
| Prefill chunk lengths | 256, 256, 256, 256, 16 | 256, 256, 256, 256 |
| Prefill FIA / SDPA calls | 480 / 0 | 384 / 0 |
| Decode SDPA calls (127 steps) | 12192 | 12192 |

The script checks publication against the donor's actual positions and page
addresses at every depth, then verifies the exact physical pages and their
reference counts at target admission. After each measured request, all live
allocations must drain, and remaining references must match cache ownership.

## Results

* `manifest.json` records order, command lines, timestamps, card, Git SHA and weight hashes.
* `round-{1,2}-{A,B}.json` contains all stage timings, actual page and row counts, call counts, outputs and release checks. TTFT ends at first delivery, TPOT averages the remaining 127 intervals, and E2E ends at last delivery. The synchronized wall time is also retained. Times use the same LM-head hook in each arm. The hook retains output tensor references during the target. CPU copies and top-five score calculations run after timing.
* `summary.json` contains both same-round pairs, their signed B-minus-A timing deltas, output comparisons within each card and across the two cards and the median paired delta. `DIAGNOSTIC` retains BF16 divergences, their first position and both arms' candidate logits at that step. Interpret timings with their status. A two-round comparison is exploratory. The output margins alone do not identify the responsible operator.
* A worker exception leaves an `INCOMPLETE` summary and its `round-*.log`. Return that log for an incomplete run, or the manifest, four worker JSON files and summary for a complete run.

The CPU suite includes the page-boundary matrix, deferred publication after ID
reuse, missing writes, eviction, and an end-to-end two-arm reduced-size fixture
using the real scheduler and a reference FIA implementation.

## Primer cost with full publication

Use `--primer-cost` on each server for the supplemental comparison based on
`0efa443`. Both arms call the production publisher throughout warmup, primer
and target. The full donor and target come from the same W3 fixture as before.
Their IDs first differ at position 3073 (one-based). A uses the entire donor as
its primer. B uses its first 3072 IDs. Both primers generate one token, and
both targets generate 128 tokens. The warm inputs, seed, 2112-block pool and
two-card AB/BA launch schedule are shared.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f /models/config.json ]; then MODEL=/models; else MODEL=/models/Ouro-1.4B; fi
OUT="$PWD/results/p106-primer-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
python -m benchmarks.ascend_full_tail --primer-cost --checkpoint "$MODEL" --out "$OUT"
```

| Expected structural observation | A full donor | B shared slice |
|---|---:|---:|
| Primer hits | 0 | 0 |
| Primer scheduled rows / prefill chunks | 4096 / 16 | 3072 / 12 |
| Primer published logical pages | 256 | 192 |
| Target borrowed logical pages / shared physical blocks | 192 / 768 | 192 / 768 |
| Target hit tokens / prefill rows / chunks | 3072 / 1024 / 4 | 3072 / 1024 / 4 |
| Target prefill FIA calls | 384 | 384 |

`summary.csv` has one measured worker per row, with the physical card,
round, order, observed counts, release check and all six timing metrics (ms).
`summary.json` compares B with A on the same card and includes both paired
deltas, percentages and the median paired delta. The target's complete output
is compared within each pair and across the repeats of each arm. The primer
output IDs are reported for inspection because their prompts differ.

Read the measured `primer_ms` first. A negative B-minus-A difference on both
cards with matching target work and outputs supports a lower cache setup cost
on this fixture. `primer_plus_ttft_ms` and `primer_plus_e2e_ms` add synchronized
primer wall time to target TTFT or E2E respectively. These sums exclude warmup
and the between-request audit. A lower setup cost can coexist with a noisy
128-token E2E measurement. The PASS flag checks mechanism and outputs; timing
deltas, including regressions, remain visible independently.

Return the manifest, summary JSON and CSV, and the four worker JSON files per
server. An incomplete worker also has a corresponding log.
