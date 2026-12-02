# Independent optimization experiments

[Section 8 PR draft](section-8.md)

Each study changes one policy or execution path in its own fixture. The table below links the dated measurements used for Section 8. Tables for the final integrated runtime are in the [Phase 2 performance appendix](../performance/performance-appendix.md).

| Study | What the comparison measures | Source |
| --- | --- | --- |
| [KV sharing and resident capacity](resident-capacity/) | A fixed 5,280-block pool at resident limits 4 and 32 | 48 reconciled timing rows |
| [Multi-request FIA](multi-request-fia/) | Legacy and paged attention on the same mixed batch | Three-round reports, including mixed FAIL |
| [Single-request FIA](single-request-fia/) | Legacy gather and paged attention on a single hit | Ordered W1 data, W3 summaries, isolated operator timings and trace |
| [Complete-tail publication](full-tail/) | One more fully written 16-token page on W3 | Both same-card pairs per device |
| [Minimal primer](minimal-primer/) | Cost of priming the shared portion of the donor | Both pairs including target and primer |
| [Generated KV reuse](generated-kv/) | Prompt-only and generated-history reuse on the next turn | Three-arm reports and numerical checks |
| [Leaf eviction](leaf-eviction/) | Reachable prefix after equal physical reclamation | 40-block NPU rounds, W3-like NPU report and recovered CPU workers |
| [Incremental hash](incremental-hash/) | Publication cost on host and end-to-end changes on NPU | Nine raw CPU scenarios, two 128K series and server reports |

[Before/after summary](incremental-optimization-results.csv) · [Exact revisions and configurations](experiment-index.csv) · [Round observations](paired-rounds.csv) · [Paired ranges](round-statistics.csv) · [Correctness](correctness-results.csv) · [CPU timings and metadata](cpu-hash-scaling.csv) · [Source coverage and missing files](evidence-coverage.md)
