# Serving and Configuration

Start with the [installation and first request](getting-started.md).
`vllm-rlt serve` uses the upstream vLLM serve parser and OpenAI-compatible
frontend, then selects the RLT scheduler and worker.

## Server Startup and Defaults

The CLI enables asynchronous scheduling and sets `generation_config=vllm`
by default. It selects `LoopAsyncScheduler` when async is enabled and
`LoopScheduler` otherwise. Without an explicit eager setting it uses eager
execution when graph mode is unset or NONE. Use `--no-async-scheduling` for a
synchronous run. The matching scheduler, worker, and plugin must be selected
explicitly when invoking upstream `vllm serve` directly.
[Direct vLLM command](getting-started.md#use-the-vllm-cli-directly)

## Launch Flags

| RLT flag | Default | Effect |
| --- | --- | --- |
| `--rlt-trace-steps` | False | Log loop spans, stages, and applicable exits or verification results. |
| `--rlt-self-speculation` | False | Enable greedy self-speculation for Inkling. |
| `--rlt-speculative-tokens` | 1 | Maximum candidates per block. Values above one require self-speculation. |

The two boolean flags also accept their `--no-rlt-...` forms. With
upstream `vllm serve`, pass the corresponding keys `rlt_trace_steps`,
`rlt_self_speculation`, and `rlt_speculative_tokens` via
`--additional-config`. RLT's CLI flags override those values if supplied.
Unrecognized keys with the `rlt_` prefix are rejected. The ordinary
vLLM flags for serving, capacity, and request ordering still apply.
The runtime picks its internal batch, layout, and prefill policy from
readiness and compatibility.
[CLI mapping](../vllm_rlt/entrypoints/runtime_args.py) · [Scheduling policy](scheduling-policy.md)

## First decode lookahead

On eligible Inkling runs, the scheduler can submit the first Decode
Prelude using the final Prefill sample on the device while its receipt
is still in flight. The first Core waits for the receipt. Queue ordering,
aging and the configured loop depth are unchanged.

This is automatic for async FCFS with independent per-pass KV on one
device or TP. Other layouts, sync or priority scheduling, prefix caching,
speculation, adapters, KV transfer and other parallelism keep their
previous behavior. To wait for the receipt as before, pass
`--additional-config '{"rlt_first_decode_lookahead":false}'`.
Use `true` to require support at startup. Per-request safety checks still
apply. See [Asynchronous progress](scheduling-policy.md#asynchronous-progress).

## Inkling admission policies

Omitting the policy keeps the existing queue order and automatic
[first decode lookahead](#first-decode-lookahead). Choose this for
interactive traffic with strict time-to-first-token targets. To favor
requests already in service, add
`--additional-config '{"rlt_inkling_scheduling":"running_first"}'`.
Combine all additional settings in one JSON object.

| `rlt_inkling_scheduling` | Behavior and trade-off |
| --- | --- |
| `running_first` | Prefer admitted requests. Waiting entries no longer age into priority, so a backlog can substantially delay new arrivals. |
| `shared_prefill` | Add bounded sharing for up to two short prompts at the head of the waiting queue. Try this when new prompts compete with long chunks. Long requests can take longer to finish. |
| `lookahead` | Require first decode lookahead and keep the existing admission order. |
| `legacy` | Wait for the receipt and keep the existing order. The explicit string `default` retains this meaning for older launchers. |

The three optimized choices require eligible async FCFS Inkling.
Incompatible settings, including conflicting `rlt_first_decode_lookahead`
values, fail at startup. Neither admission policy guarantees a maximum
wait. See [Aging](scheduling-policy.md#aging) for the resource limits.

## API and Streaming

The examples use `POST /v1/completions`. Text chat requests can use the
upstream chat template and `/v1/chat/completions` for checkpoints with an
appropriate template. RLT consumes the resulting nonempty prompt token IDs.
The upstream frontend manages HTTP streaming with the `stream` request
field. Qualification commands use the completions endpoint.
[First request](getting-started.md#5-send-your-first-request) · [Example client](../examples/README.md)

The scheduler rejects multimodal inputs, prompt embeddings,
`prompt_logprobs`, `prompt_logprob_token_ids`, and structured outputs.
It also requires generative sampling parameters. Generated-token
logprobs are distinct from prompt logprobs. Speculative block sampling can
fall back to ordinary decoding when its sampling restrictions are not met.
[Request validation](../vllm_rlt/core/scheduler.py) · [Compatibility](compatibility.md)

## Request-Level Loop Options

Send these as an object under `vllm_xargs`. In Python sampling parameters,
they are carried under `extra_args`.

| Option | Format and effect | Applicable checkpoints |
| --- | --- | --- |
| `rlt_target_loops` | Positive integer at most the configured depth. Sets later decode depth. | VarLoop, Ouro, and Looped Qwen3.8-27B. Fixed Inkling and Dory accept only the configured count. |
| `rlt_exit_threshold` | Number in `[0, 1]`. Enables learned decode exit below 1. | Ouro |
| `rlt_min_loops` | Positive integer at most the configured depth. Earliest allowed gate exit. | Ouro |
| `rlt_max_loops` | Positive integer at most the configured depth. Caps decode depth in the adaptive option set. | Ouro |

Omitting these options uses the configured depth without a learned exit
threshold. The minimum cannot exceed the maximum. A fixed target cannot
be combined with threshold, minimum, or maximum settings. Prompt
prefill and the first generated token use the full configured depth.

```json
{
  "model": "inkling",
  "prompt": "The capital of France is",
  "max_tokens": 16,
  "temperature": 0,
  "vllm_xargs": {"rlt_target_loops": 1}
}
```

Ouro can instead use `"vllm_xargs": {"rlt_exit_threshold": 0.5,
"rlt_min_loops": 1}`. That threshold is an example configuration.
Check output quality and observed depth before selecting it for an application.
[Request option validation](../vllm_rlt/core/request.py) · [Accuracy](accuracy.md)

## CUDA Graph Startup

An explicit compilation configuration can enable loop capture for Inkling.
Start with a working eager configuration and keep the remaining flags
unchanged when comparing execution modes.

```bash
vllm-rlt serve ./inkling-varloop --served-model-name inkling --language-model-only \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":[1,2,4,8]}'
```

These bucket sizes are an example, with prefill measured in tokens and
decode measured in requests. The runtime can use eager execution for
incompatible shapes. [Graph modes and fallback](cuda-graphs.md)
