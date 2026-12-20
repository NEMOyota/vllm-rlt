# First Decode on two H100s · evidence index

[Results and plots](../../../PR4-PROFILING.md) · [Reproduce](../../../tools/pr4/c1/README.md) · [Main study](../../../QUALIFICATION.md)

F combines #257, #292 and #293 with the original Inkling scheduling policy. G2 adds #294 with `running_first`. Each request ran alone on a TP2 server. This lets us observe the first Decode lookahead without contention between requests. W1 used 128 input tokens and W3 used 4,096. Both generated 128 tokens.

## Unprofiled measurements

| Files | How to read them |
|---|---|
| [Windows](unprofiled.csv), [medians](medians.csv), [comparison](comparison.csv) | Three rounds per shape and configuration. Rates are output tokens/s or requests/s. Latencies are in ms. For each percentile, take the median of its three window values. The ranges describe one service start per arm. |
| [Client](client.csv), [paired changes](pairs.csv), [components](components.csv) | Match by workload, round and zero-based prompt index. Changes use G2 minus F. The component percentiles pool complete requests. Use TTFT plus the first delivery gap on **each request** for time to the second output. |
| [Text matches](output-pairs.csv) | All 48 pairs have matching generated text. Three rounds repeat the same eight prompts per workload. Text hashes in the client table allow separate verification. |
| [Earlier components](previous-components.csv), [earlier summaries](earlier-delivery.csv), [earlier pairs](earlier-pairs.csv) | Historical observations including the 64-request runs. Keep them separate from this supplement. |

All 96 requests count toward the benchmark. The W3 G2 stream at round 2, index 6 contained 126 observed intervals for 128 tokens. We excluded only that pair from the component breakdown, leaving 24 W1 and 23 W3 pairs. The first gap was shorter in all 47. Counting from request send, 23 W1 and 20 W3 pairs reached the second output sooner. These are intervals observed by the client. Buffering can affect the values.

## Timeline downloads

Each compressed Chrome trace contains both F and G2 and both tensor-parallel ranks. Download the raw file, decompress with `gzip -dc` and open the resulting JSON in a compatible trace viewer such as Perfetto.

| Prompt | Ops only | Full instrumentation | Whole request | First Decode |
|---|---|---|---|---|
| W1 | [Trace](W1-ops-transition.json.gz) | [Trace](W1-full-transition.json.gz) | [PNG](../../../charts/pr4/c1/W1-request.png) | [PNG](../../../charts/pr4/c1/W1-handoff.png) |
| W3 | [Trace](W3-ops-transition.json.gz) | [Trace](W3-full-transition.json.gz) | [PNG](../../../charts/pr4/c1/W3-request.png) | [PNG](../../../charts/pr4/c1/W3-handoff.png) |

The downloadable excerpts cover the final Prefill Coda, the first Decode Prelude and the first Core 0. Each arm has its own time origin at the scheduler's entry to consume the last Prefill sampling result. The JSON places that origin at 50,000 µs to keep earlier events positive. Subtract 50,000 µs from the stored `ts` to compare with receipt-relative tables. The two services ran separately. The worker tracks retain correlated launches, kernels, memory operations and synchronization calls in the selected ranges. Gaps can contain unobserved activity.

The full-request charts align at client send and use the ops-only plotting inputs for [W1 F](W1-F.json.gz), [W1 G2](W1-G2.json.gz), [W3 F](W3-F.json.gz) and [W3 G2](W3-G2.json.gz). These four chart files use the renderer's own format. [Client chart](../../../charts/pr4/c1/client.png)

## Instrumented measurements

| Files | Scope |
|---|---|
| [Launch commands](commands.json), [service resources](resource-checks.csv), [profile checks](profile-checks.csv) | Server and client arguments, mode settings, KV and graph inventory, diagnostic durations and output checks. The run-specific root is normalized to `/RESULTS`. |
| [Engine](timeline.csv), [passes](passes.csv.gz), [rank skew](skew.csv) | Time in µs from first scheduler entry, plus rank 0 minus rank 1 submission and execution timestamps. A submission starts at MP executor entry. |
| [Handoff](handoff.csv), [GPU boundary](boundary.csv) | Sampling consumption, commit, CPU submission, graph launches and device timestamps by rank. Handoff times use the receipt as zero. Graph-linked kernels are a subset of all kernels attributed to each pass. |
| [Phases](phase.csv), [changes](phase-change.csv), [kernels](kernels.csv) | Ops-only launch correlations and phase costs. Engine time repeats on each rank. Do not add it twice or sum overlapping device durations as wall time. |
| [Full profiles](full.csv), [shapes and stacks](full-detail.csv) | Full-mode CPU operators and allocator observations. Allocation events alone cannot establish peak memory or a leak. |
| [Trace inventory](traces.csv) | The names, byte sizes and SHA-256 values of 16 original Kineto files, covering two shapes, two arms, two modes and two ranks. |

The original traces, service logs and request payloads remain in the private experiment archive. Its size is 296,483,717 bytes and its SHA-256 is `519786ef51297f5cb0e88ad2c514513ab514a08c6ee1f339de6cd7235e24e4f8`. The public excerpts retain relative times and exclude local paths and request content. The [extractor](../../../tools/pr4/c1/extract.py) checks each rank's kernel counts and boundaries against the handoff table.
