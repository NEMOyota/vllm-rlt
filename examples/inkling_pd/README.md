# Single-host Inkling prefill/decode handoff

This experimental recipe runs two synchronous, eager plugin instances on one host. Use two GPUs per instance, the same trusted checkpoint and vLLM build on each side, three full passes, separate pass caches and greedy sampling. Both endpoints and the benchmark client must have exclusive access to the same private staging directory. The benchmark uses fixed output lengths with EOS ignored.

On P, all prompt chunks run through Prelude, all three Core passes and Coda. P samples token T0 once. Its final Coda forward exports the live logical token positions from every cache group before the sampled token is returned. Full attention retains the whole prompt. Sliding attention and the paged Short Conv K/V, attention and MLP histories retain the group's configured lookback. Each P rank stages only its own shard. Full prompt completion is the transfer boundary. Intermediate AttnRes, hidden stack and loop progress do not cross it.

D receives the prompt IDs plus T0. A one-use ticket binds both rank payloads to the prompt and the producer receipt to the exact sampled history. D reserves local pages, imports each rank's shard into its own group-specific block table, and runs the one pending input at position L. Its first forward is the one-token tail of a new vLLM request. Subsequent positions use ordinary decode. D samples T1 onward. The client accounts for T0 in the output budget. The checkpoint and rank layout are deployment prerequisites. There is no rank resharding.

The scheduler reuses vLLM's external-token allocation and the MRv2 per-layer KV views. Like vLLM's ExampleConnector, the transport stages tensors in safetensors on a shared filesystem. It supports Inkling's hybrid cache groups and partial pages. It does not run the stock NIXL or ExampleConnector protocol. A private tmpfs avoids disk I/O. Sequential copies and host memory traffic are part of the measured cost. The optional scheduler is selected explicitly. A worker error on a transfer prevents all ranks from starting that batch with partial pages. Normal scheduler cleanup retires each affected request; other requests co-scheduled in that failed batch also receive an error. The example client owns the ticket directory and removes it when the request terminates. Operator cleanup is required after a client process crash.

## Reproduce

Install the plugin and matched vLLM 0.35.0rc0 with Inkling CUDA support. Use checkpoint `thinkingmachines/TML-d24-varloop-research` at `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`. Reserve four GPUs and sufficient tmpfs space for both rank shards of all in-flight prompts.

```sh
export MODEL_DIR=/path/to/pinned-checkpoint
export RLT_PD_ROOT=$(mktemp -d /dev/shm/rlt-pd.XXXXXX)
CUDA_VISIBLE_DEVICES=0,1 examples/inkling_pd/serve.sh prefill 8101 &
CUDA_VISIBLE_DEVICES=2,3 examples/inkling_pd/serve.sh decode 8102 &
```

Once both health endpoints respond, run:

```sh
python examples/inkling_pd/bench.py --prefill http://127.0.0.1:8101 \
  --decode http://127.0.0.1:8102 --root "$RLT_PD_ROOT" --output rounds.jsonl
```

The ordinary single-instance control runs requests on P without a handoff ticket. The equal-budget control distributes independent whole requests across P and D. Each result includes generated IDs, elapsed wall time, first-token time, individual inter-token intervals, and per-rank export/import bytes and durations.
