# Ascend profile figures for #315

This is an offline reader for a completed GLM-5.4 `profile.sh pair` run. It opens files in the existing capture directory for reading and writes to a separate, new directory. No model, NPU, Docker, profiler, third-party Python package or network is needed during extraction. Use Python 3.10 or newer.

```bash
python3 -B experiments/glm54_w/profile_timeline.py "$WORK" --out "$NEW_OUTPUT"
```

Use the run root containing `run/summary.json` for `WORK`. Keep the complete original directory. The terminal prints the status and any gaps for each workload. An incomplete track or bad rank inventory marks the pair `REVIEW`. The other workload is still processed. An unmatched input fingerprint or runtime prevents producing a paired report.

| Output | What to inspect |
| --- | --- |
| `W1.svg`, `W3.svg` | Comparable single-request timelines derived from ops-only events, with an aligned zoom. Read the scope and review flags below. |
| `timeline.json` | Small report for offline review and regenerating both timelines. Includes verification of rank counter deltas, tool versions when recognized, aggregate coverage, checksums and time bins. |
| `kernels.svg` | Paired entries from the intersection of the two ops-only top-five lists. Cumulative kernel work can overlap. |
| `refill.svg` | One separate, profiler-off W3-C16-N32 wave. Shows all submission indices, including the 16 refill requests. |

Keep raw events, device logs, stacks and any request data private. Review `timeline.json` before transferring it. To regenerate the two timeline images on another machine, run the following from this checkout.

```bash
python3 -B experiments/glm54_w/profile_figures.py timeline.json --out plots
```

Give the same renderer the original `run/summary.json` to generate the two supporting figures. GitHub PR comments accept PNG uploads. A local conversion option is `inkscape plots/W1.svg -w 1984 -o W1.png`.

## Reading the timelines

- The ops-only session encloses one warmed generation. Align Native above RLT on the same client submission origin. The zoom uses the same duration on both sides, starting at the first token seen by the client. Its width is 120 ms or the shorter remaining request duration if smaller. No rescaling of individual arms.
- Join the request's `submit_wall_ns`, `first_wall_ns` and `end_wall_ns` to profiler microseconds using the shared host epoch. No shift to the first kernel. Engine monotonic timestamps never enter this join. The client marker is a visible first-token boundary. Exact device-side prefill completion, chunk boundaries and decode iteration numbers require further markers or flows. Async work may straddle that marker.
- For each row, union clipped event intervals before computing coverage in 320 equal bins. The compact report encodes the rounded coverage bytes as base64. Durations and internal gaps come from the original intervals. Union times in different rows may overlap.
- Read named `X` events from `trace_view.json`, retaining the busiest CPU operator thread, runtime API thread and hardware stream by union duration for each request. An equivalent track means the same selection rule on both sides. Physical thread and stream IDs may differ. Metadata may follow the events. Unrecognized or missing tracks remain unresolved.
- Read all positive-duration `kernel_details.csv` intervals and separately mark kernels whose name or type starts with HCOM or HCCL. The longest internal gap is between consecutive merged kernel intervals inside the zoom. Leading and trailing gaps are censored. A gap does not establish hardware idleness or an attribution to CPU overhead. HCCL kernel coverage does not measure exposed communication latency.
- `named_rt_calls` counts recognized rt* API events by start time before/after the client marker. Missing categories have no matching names. Graph replay may hide individual launches. `until_first_ms` clips intervals at the marker. Subtract it from the corresponding overview union to obtain coverage after that point.
- Independently inspect the full captures' operator tables for references to selected RLT files. Counts are nonexclusive. No stacks, payloads or paths enter the digest. The script checks the per-rank RLT inventory separately for all four captures. A single rank's trace cannot establish eight-rank synchronization.
- Keep the three-wave profiler-off measurements separate. The single-node W4A8 configuration is specific to #315. It cannot qualify an unquantized BF16 claim. The [upstream evidence guide](https://github.com/InferMatrixLab/vllm-rlt/blob/main/.agents/skills/vllm-rlt-review-pr/references/ab-evidence.md#single-request-profiling-analysis) also calls for access to the underlying traces. State any sharing limits explicitly.
