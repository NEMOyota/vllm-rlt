# Single-request prefix-hit prefill on Ascend (P0-03)

Run on one assigned 910B3 or 910B4 per machine in the Ouro BF16 / CANN 9.0.0 environment used for `deb103d`. Each pair runs serially on the same physical card. Both arms use the same checkout, weights and paged-prefill configuration. Arm A restores the old single-range dispatch guard inside the benchmark. Arm B uses the production dispatcher. A new engine gives each arm its own KV pool and prefix state.

| Case | Input / output | HIT tokens | Target HIT prefill | Pool blocks | Expected HIT prefill calls A → B |
| --- | --- | ---: | --- | ---: | --- |
| W1 | 128 / 128 | 96 | 1 × 32 | 128 | 96 SDPA → 96 FIA |
| W3 | 4096 / 128 | 3072 | 4 × 256 | 2112 | 384 SDPA → 384 FIA |

Both cases use seed 797543261, 16-token pages, one resident, greedy sampling, four loops, packed prefill, a 256-token chunk limit, reserved KV and `allow_hf32=False`. OFF and MISS expect zero hits and zero prefill FIA calls, including W3's later cold chunks. MISS changes only the measured donor's first token to force a miss. The warm donor, full-length warm target and measured primer finish before the measured target is submitted. All target arms generate the same input from the W-series generator.

## Server commands

Choose the assigned card before starting. Run the following on each machine inside the original container, with the model already mounted. Override `MODEL` if the weights are elsewhere.

```bash
git clone --single-branch --branch experiment/ascend-single-fia-integration \
  https://github.com/NEMOyota/vllm-rlt.git rlt-p003-ab
cd rlt-p003-ab
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
if [ -f /models/config.json ]; then MODEL=/models; else MODEL=/models/Ouro-1.4B; fi
OUT="$PWD/results/p003-$(hostname -s)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python -m pytest -q --run-npu -m npu tests/test_ascend_varlen_prefill.py
python -m benchmarks.ascend_single_fia_ab bench --checkpoint "$MODEL" --out "$OUT/bench"
python -m benchmarks.ascend_single_fia_ab profile --checkpoint "$MODEL" --bench "$OUT/bench" --out "$OUT/profile"
python -m benchmarks.ascend_single_fia_ab audit --capture "$OUT/profile" --out "$OUT/audit"
```

**Benchmark.** Each case has four HIT pairs in alternating A/B order and two pairs per cold control, one in each order. This measures 32 full target requests across W1 and W3 on one machine. Every run records all 128 output IDs, first-token delivery time, observed logical prefill spans, prefill SDPA/FIA and subsequent decode calls. It checks completion, depth for every generated token, and the active blocks after drain. `pairs.csv` gives raw A/B TTFTs and their within-card difference. Positive `saved_ms` means B delivered its first token earlier. Compare the median and range with the OFF and MISS controls. Two control pairs are a regression screen. Use more control observations before attributing a small timing change to the dispatcher.

**Correctness.** The paired result includes input identities, observed hits/spans, route counts, complete output IDs and repeatability. A token flip retains both outputs and the first differing position, and marks the pair `DIAGNOSTIC`. The cache-on comparison against OFF has its own `cache_output_status`. Report both statuses when interpreting timing. The NPU tests also compare attention values to dense FP32 causal attention with explicit tolerances across real published prefix pages, layers and loop depths.

**Trace.** Only W1 HIT is captured, once per arm, from target submission through first-token delivery. The output budget stays at 128 and the target is aborted after collection. Use the unprofiled runs for TTFT. The audit reuses exported traces or runs torch-npu's offline CANN analysis. Its A-side check expects three host index-selects per attention read (two length-128 K/V indices and one length-32 Q index), plus one output index-copy. It checks for zero such calls in B's 96 read windows and for a named FIA device task. KV writes live outside these windows. Unknown index shapes, missing FIA kernel names or inconsistent captures require trace review. `ops.csv` covers the whole target window and may still include scatter operations used by KV writes.

## Reparse the deb103d microbenchmark traces

Set `OLD` to the directory containing `w1-trace.json` and/or `w3-4-trace.json` from the earlier operator experiment. Run once per existing directory, selecting only the files present. This command can run offline with CPU PyTorch.

```bash
OLD=/path/to/existing/microbench/profile
python -m benchmarks.ascend_single_fia reparse --trace-dir "$OLD" \
  --cases w1 w3-4 --out "$OUT/micro-reparsed"
```

For a directory containing only `w1-trace.json`, use `--cases w1`. Offline summaries recover operator times and counts. The trace alone cannot reconstruct the original profiled-output comparison, which is recorded as `matches_unprofiled: null`.

## Files to return

| Directory | Files | Use |
| --- | --- | --- |
| `bench/` | `environment.json`, `runs.json`, `pairs.csv`, `summary.csv`, `summary.json` | Recompute paired TTFT and inspect full outputs, route counts and differences |
| `profile/` | `environment.json`, `captures.json` | Confirm target identity, first token, reservation and route in each capture |
| `audit/` | `audit.json`, `ops.csv` | Check readback operations, device tasks and window coverage |
| `micro-reparsed/` | `profile_windows.csv`, `profile_ops.csv`, `summary.json` | Recovered operator microbenchmark results |

Keep both W1 `trace_view.json` files and their raw CANN captures on the server for follow-up if the audit reports `REVIEW_TRACE`.
