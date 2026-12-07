# Inkling 1P1D local qualification

| Execution | Outcome |
|---|---|
| Repository suite, CPU vLLM 0.35.0rc0, PyTorch 2.15.0+cpu | 551 passed, 200 skipped. The CPU-only test process set the unspecified platform's device type to CPU for CLI parsing. GPU and environment-dependent skips are excluded from the pass count. Ruff and the repository mypy configuration passed. |
| Native connector scheduler with simulated worker replies | Validated native pull metadata, per-group external allocation, P lease ownership, staggered rank acknowledgements and rank failure, decode admission, cancellation, timeout, invalid pages and fail-stop quarantine. |
| CPU descriptor recording transport | vLLM's pinned HMA planner, native worker registration and READ construction exercised three attention and three Short Conv pass views in LBNHC and LBHNC. Tested four and eight heads per local shard. The recorder applies the resulting byte ranges and checks other storage stays intact. These tests simulate a local worker; separate tests exercise the TP1/TP2 rank maps and TP2 output aggregator. |
| 4 × RTX 3080 20 GB, P(TP2) + D(TP2), tmpfs | Regressed the reference backend twice. At input lengths 32 and 513 all 96 attention/conv tensors on each rank matched the colocated reference on export and import. All five natural tokens per request matched. For each length and rank the producer logits and four decoder logits matched exactly under fixed history. Missing shard returned 400, corrupt shard returned 500, cancellation drained the service, and 12 subsequent reuse requests succeeded. |
| NIXL on H100 | Pending. Device-memory registration with a real peer, GPU-to-GPU READ, IPC/NVLink route, native fault handling and performance have no hardware result yet. The feature requires explicit selection. |

## C8

Eight independent prompts of 128 tokens were submitted to each arm. The witness saved a digest of each complete logits vector, the natural argmax, the physical row schedule, and each rank's attention and convolution state. A fixed per-request token history prevented one changed token from altering all later comparisons.

* Across eight requests, 96 states and two ranks, **1,536/1,536** P exports matched the independent D readback byte for byte in both runs.
* Relative to the colocated reference, the producer already differed before transport. At the prompt boundary 513/768 state tensors matched exactly on rank zero and 512/768 on rank one.
* Two colocated repeats reproduced all 256 full-vector digests per rank with matching geometry. D versus colocated matched 31/248 full-vector digests and 246/248 natural greedy choices on each rank. The same two changes occurred in both runs, at zero-based (request, output position) (1, 22) and (7, 13).
* No D sample had a fully matching physical execution signature against that colocated run. The direct page witness rules out corruption of the transferred live tensors in these trials. The unmatched upstream state and decode geometry prevent assigning either flip exclusively to a particular BF16 kernel or to the decoder batch width.

At both greedy flips the physical width, token count and the affected row's lane were identical on every pass. The peer positions differed. At (1, 22) a single peer was one position ahead on D, and the natural token changed from 16 to 15. That request already had eight nonidentical prefill states per rank. At (7, 13) several peers differed in position, source and colocated prefill used different chunk geometry, and 95/96 and 96/96 prefill states differed by rank. The natural token changed from 150441 to 177888. For both requests the first decoder logits digest already differed at output index 1, before either argmax flipped.

Raw results, tensor witnesses, row schedules, per-rank diagnostics and restoration probes live in the private experiment directory on the GPU host. Both historical HTTP endpoints generated two tokens after the final restoration.
