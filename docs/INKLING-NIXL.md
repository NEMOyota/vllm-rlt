# Native pull adapter for Inkling Direct

P computes the whole prompt of length L and samples the first token T0 after final CODA. Each pass-specific attention layer and Short Conv owner stores its persistent history in the vLLM paged cache. At the boundary tested here the checkpoint has 48 attention owners and 48 Short Conv owners. A full-depth request restarts on D with token history `prompt + T0`, position L and the same loop budget. D computes T0 to sample T1. Intermediate loop tensors, a final hidden vector, logits and RNG state are outside the handoff. The supported sampling mode is greedy.

## Ownership

| Owner | Responsibility |
|---|---|
| Model adapter | Checkpoint layout, full-depth greedy contract, producer-sampled T0 and complete device views. Each core layer has three distinct attention and convolution entries. |
| Plugin scheduler | Bind a one-use UUID ticket to the sampled history and native descriptor, reserve D pages, park requests, decide when a request can execute and when pages can return to the pool. |
| vLLM cache manager | Allocate local physical blocks per group. Full-attention pages live from token zero. SWA groups retain the live tail plus any necessary boundary page. P and D block numbers can differ. |
| Native NixlConnector | Register the actual device views, exchange worker handshakes, choose TP peer and region, build physical READ descriptors, manage leases/heartbeats and report per-rank completion and failure. |
| tmpfs reference | Export and import logical live rows through rank-specific Safetensors. It remains independently selectable. A native ticket directory holds control metadata only. |

Only a trusted local producer publishes a descriptor. Its atomic receipt is bound to the digest of the exact prompt and T0, group layout, equal TP and native registration generation. The consumer rejects incomplete or expired receipts and direct client-supplied native parameters. Native peer identity and registration compatibility are checked again during handshake. Each engine uses the same immutable weights and a private directory per run. Native remote expiry uses the same host monotonic clock. This protocol is scoped to one host.

The plugin registers every pass's real device views through MRv2 and checks their names, device, BF16 type, shape, placement in the shared backing allocation, strides and group block width before the scheduler advertises them. A kernel layout requiring a different physical-page interpretation currently fails startup. Transfer groups may overlay the same starting address. The worker checks each named view against its native physical allocation plan. vLLM owns region offsets, block strides and any kernel block splitting. Short Conv uses attention-shaped pages with a zero value-head width and a sliding window. It has no separate host tensor on the native route.

On D, the adapter allocates external tokens at length L, verifies the source and destination group tails cover every live token, and gives native pull the complete local block table. It suppresses zeroing of connector-loaded groups. A dedicated zero-token control step binds native metadata once and polls it. An RLT dispatch can execute multiple physical MRv2 forwards. Reusing the metadata on each would submit the same pull more than once. Model-only steps and transfer steps alternate while there is pending work. This conservative polling policy needs hardware timing.

P retains the source pages while a lease is active. Its model-runner request slot can be reused independently. D advances to L only after the native executor aggregates all expected rank completions. A failed receive produces a terminal error. Cancellation and timeout leave active destination pages quarantined. Completion releases a canceled request's pages. If quiescence is still missing after a second timeout interval, the engine raises a fatal error instead of returning those pages to its allocator. vLLM shuts the model executor down before tearing down scheduler resources. Native producer lease expiry and real device failures still require hardware qualification.

## Source trail and contributor overlap

RFC #238 assigns §3.6 to NEMOyota and mglyn. A read-only search of PR titles on the `vllm-rlt-plugin2` base on December 7, 2026 found no NIXL/1P1D implementation under those terms. Private work and differently titled changes remain possible. RFC #111 describes stable scheduler and transfer ownership on the older architecture. #142 is a closed, unmerged walkthrough against `main`. Its boundaries informed the adapter. The implementation uses the pinned plugin2 worker and native NIXL connector. The author deferred public submission and contributor wording. [RFC #238](https://github.com/InferMatrixLab/vllm-rlt/issues/238) · [RFC #111](https://github.com/InferMatrixLab/vllm-rlt/issues/111) · [Walkthrough #142](https://github.com/InferMatrixLab/vllm-rlt/pull/142)

Native source at the tested pin covers all-group HMA clipping, external-page allocation, MRv2 registration, pull descriptor construction and all-rank aggregation. The Phase A script follows the NIXL 1.5.2 Python tensor interface. [vLLM NIXL](https://github.com/vllm-project/vllm/tree/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/distributed/kv_transfer/kv_connector/v1/nixl) · [NIXL examples](https://github.com/ai-dynamo/nixl/tree/v1.5.2/examples/python)
