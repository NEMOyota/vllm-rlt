# Coverage and outstanding records

The final targeted NPU evidence gap is closed. Both devices passed all 29 selected cases at `145e71f`. [Device manifests, JUnit and timing records](../regression/final-npu/README.md)

- **Long-prefix cold-leaf pressure:** the historical W3-like summary quotes TTFT reductions of 80.27% / 78.79%. The raw paired server outputs were unavailable. For raw-level verification, provide each server’s manifest, summary and the two LRU/leaf round pairs at e9a7e39/0a5914f (0c8a3fa harness). The medium-pressure experiment has independent report tables.
- **Short-output incremental hash:** host counters are available. No NPU results for the 4096/4 dense supplement at 72bb113 were identified. If already run, provide per-device timing and count JSON (both arms and rounds), manifest and summary to report end-to-end rates.
- **Other historical NPU optimization studies:** the archive includes the supplied six-round capacity reconciliation and server report tables for FIA, full-tail publication, primer, generated KV, eviction and hash. Original per-arm server JSON for these earlier isolated studies is unavailable locally. The full Phase 2 worker measurements are present.
- **CPU hash cross-check:** the archived 131072-token median publication wall time is 2166.964199 ms versus 55.843356 ms (38.80×). A draft mentioned 51.39×. Its source run is unidentified. Use the archived value unless a separately identified run is supplied.
- **Numerical attribution:** nine exceptional matrix case/seed inputs lack independent same-input operator replays. Specialist tensor/trace bundles remain on the servers. There is no B4 corrected async replay or equivalent full specialist series here. The HF snapshot revision of the downloaded runtime weights was unrecorded and the independent HF reference skipped. Checksums pin the actual weights.
- **Stability scope:** measured cohort times are available. Whole-job duration, an allocator peak for each stability task and longer soak results are unavailable. The archive retains the finite three-cycle results.

The [Section 8 source inventory](../optimizations/evidence-coverage.md) lists the exact missing server exports. A W3-like leaf eviction CPU run and all ordered W1 FIA timings were recovered. The [earlier 128K CPU series](../optimizations/incremental-hash/128k-run-provenance.csv) at 255c849 yields 40.69×. No identified run supports 51.39×.

The single-request A/B archive contains first-token operator comparisons and complete application token delivery. Paired whole-request Ops-only and Full CPU/CANN/NPU track exports, allocation histories and stacks remain unavailable. [Profiling evidence and requested source files](../performance/profiling/source-index.md)
