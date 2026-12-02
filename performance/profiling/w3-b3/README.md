# W3 profiling on two Ascend 910B3 cards

The launcher runs four measured targets. Each worker starts a fresh process and engine, runs the Phase 2 warmup, and generates all 128 target tokens. Only the region recorded by the profiler differs between the two modes.

| NPU and CPU affinity | Mode | A (first wave) | D (second wave) | Recorded window per target |
| --- | --- | --- | --- | --- |
| 2, CPUs 48–71 | Ops-only | Upstream OFF | Final PR primed HIT | Target submission through token 128 and synchronized drain |
| 3, CPUs 72–95 | Full | Upstream OFF | Final PR primed HIT | Last prefill chunk at input positions 3840–4095, through visible token 2 and synchronization |

Both modes enable CPU and NPU activity. Ops-only disables shapes, memory and stacks. Full enables all three. After token 2 the Full worker exits the profiler and completes tokens 3–128 on the same engine. Full-request hardware timelines come from Ops-only. Full supplies local shape, allocation and stack evidence.

## Run

Run in the original B3 container with cards 2 and 3 available. Set a fresh results directory on a volume with room for two long traces, two short traces and offline exports.

```bash
export MODEL=/path/to/Ouro-1.4B
export OUT=/workspace/w3-b3-minimal-01
bash performance/profiling/w3-b3/run.sh --parallel
```

A loads upstream `4821d47`. D loads the final PR `145e71f`. The launcher creates detached worktrees and reuses the Phase 2 fixture, sampling, engine setup and warmup from `adbb3c3`. W3 uses 4,096 input tokens, a 3,072-token shared prefix, 128 output tokens, 2,112 physical KV blocks of 16 tokens each, a 256-token prefill chunk and step budget, and a resident limit of one. Both arms use native BF16, greedy sampling, four loops, HF32 off and seed 797543261. D completes a zero-hit primer before the target. A computes sixteen prefill chunks and D computes four.

Each wave captures the two modes concurrently. Its two exports and analyses run serially. The launcher keeps each mode's A/D pair on the same card and checks the effective CPU set. Every target is compared with its archived Phase 2 output, including token IDs, exit depths, finish reason, hits, prefill spans, route counts and KV release. The short window must cover exactly the final 256-row chunk and close at token 2.

An export or analysis failure preserves the request and raw capture. The launcher reports the gap and continues with the other planned jobs. Rerunning the same command with the same output directory reuses completed target records and retries offline processing. A failed generation check or an interrupted capture requiring investigation stops the run. The launcher schedules no replacement targets.

## Return the compact evidence

```bash
(cd "$OUT/public" && sha256sum --quiet -c SHA256SUMS) &&
tar -C "$OUT" -czf "$OUT/w3-b3-minimal-summary.tar.gz" public
```

- `report.md` links to same-scale A/D timelines, prefill and decode zooms, phase and operator tables, source and the original unprofiled W3 comparison. The Full overview covers only the short window.
- `manifest.json` records the four planned jobs, actual coverage, verification results and missing evidence. `COMPLETE_FOR_PLANNED_WINDOWS` applies to the two whole Ops-only and two short Full captures.
- Per-run public records include checks of the output length, exit depths, finish reason, output digest, route and resource release. `trace-index.csv` records the raw export sizes, hashes and relative private locators. `SHA256SUMS` covers the return package contents.
- Raw traces, event stacks, original profiler exports, complete token sequences and private logs stay under `$OUT/private/`. An approved external link can be added separately when an owner releases an artifact.

All four 910B3 targets completed. The before/after runs produced identical outputs and exit depths across both capture modes. [Results and six timelines](results/report.md) · [Manifest](results/manifest.json) · [Original export digests](results/trace-index.csv). The [unprofiled Phase 2 pairs](https://github.com/NEMOyota/vllm-rlt/blob/6e436fcc49a6be6ef7509dfef9e1a9214b1ea4e1/performance/rounds-all.csv) supply the speed comparison.
