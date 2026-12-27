# GLM-5.4 Ascend TP8 evidence

These optional offline experiments run native vLLM-Ascend and the RLT backend on the same eight devices. The backend is based directly on PR 307. It uses one TP8 group with EP8 and DP1. The scheduler, DP integration and the serving configuration are unchanged.

Run **one plan at a time** on a dedicated idle host. Use a fresh private directory under a writable bind mount, with a clean clone in `repo/`. The container must already be running. The script checks its image configuration ID and mount, device idleness and two service listeners. It does not start a service or install packages.

```bash
# From the private directory on the host, set the variables locally.
python3 -I -B repo/experiments/glm54_w/host.py "$PLAN" --exclusive \
  --container "$CONTAINER" --image "$IMAGE_CONFIG_ID" \
  --mount "$HOST_MOUNT" "$CONTAINER_MOUNT" --model "$CONTAINER_MODEL" \
  --commit "$COMMIT" --sharegpt "$LOCAL_JSON"
```

Omit `--sharegpt` for `functional`. For performance plans supply the original frozen ShareGPT JSON at a host path within the mount and outside the repository. Its SHA-256 is checked on the host and in the container. Never commit the corpus, experiment directories or raw logs.

| Plan | Arms | Work per arm |
| --- | --- | --- |
| `functional` | RLT | Fourteen functional cases with one load |
| `snapshot` | Native then RLT | W1-C1-N8, W2-C32-N64, W3-C1-N8, W4-C32-N64, W7-C32-N64, one measured wave each |
| `full` | Native then RLT | Fourteen W1–W7 points, three measured waves each |
| `full-sweep` | Native then RLT | Full plus 128/128 C4, C8 and C16, three waves each |

All plans enable asynchronous scheduling, eager prefill, FULL_DECODE_ONLY and automatic KV allocation at 0.96 utilization. Eight ranks must agree on the effective configuration. Graph buffers, the model and the KV pool stay resident for the arm. A release check separates arms.

## Functional checks

Compare the three graph repeats and a replay-disabled control on the same RLT engine. Verify two- and three-request decode including padding, the six prompt lengths around 128 and 2048, actual outstanding scheduler submissions and stage replay deltas. Each rank performs an isolated reorder check, then a separate three-request run overwrites the seven live Top-K buffers after Core 0. Independent copies are checked before Core 1. Hooks are absent from the performance plans.

## Performance checks

Eight unmeasured warmup requests precede each case. W1–W5 use exact token counts, W6–W7 allow EOS with a cap of 512. Prompt IDs are fingerprinted before model load. The driver measures at the AsyncLLM streaming boundary. Client semaphore waiting is excluded from TTFT and included in the wave wall time. Wave rates use actual emitted tokens. Request quantiles are computed separately within each wave, then summarized by medians. The RLT replay counters are measured per rank in Prelude, Core 0, Core 1, Coda order. Native capture sizes alone provide no native replay count.

`COLLECTED` means both arms completed and released. It does not establish accuracy or RFC qualification. A snapshot or unequal automatic KV capacities leave the numeric floor unset. The full comparison reports a five-metric screen at 0.95 and marks differences in per-request lengths and stop reasons. The optional C32 gain screen requires identical work and nonoverlapping throughput ranges.

The performance plans run independently of the functional verdict. They do not compare generated token IDs. Different KV capacities, different amounts of work and slow results do not stop collection. A nonempty completion within budget that ends early on a fixed workload, a short length-capped completion, or inconsistent replay counters produce a `DIAGNOSTIC` entry. The affected point retains the actual measurements and has no numeric floor. A natural EOS on W6 or W7 is expected. Wave 0 is warmup.

Missing ranks, incorrect runtime configuration, mismatched input IDs, empty generations, missing or failed final responses, and output beyond the requested cap still fail the run. Each performance wave has its own timeout of two hours for a snapshot or twelve hours for a full plan. There is no cumulative arm deadline. Engine, collective and worker RPC timeouts still apply.

## Results and stop requests

Read `run/feedback.md` after completion. Keep the other files private. Each completed wave is appended to `run/<arm>/waves.jsonl`. To request an orderly stop, create an empty file called `STOP` in the private directory beside `repo`. A running wave or functional case may finish first. No following arm is started after the stop is observed.

If the report reaches 28,000 bytes, the host keeps the detailed report in `run/feedback.full.md` and writes a short handoff to `run/feedback.md`. This does not block the next arm. Transient release probe errors are retried only within the existing release window. An unconfirmed release prevents the next arm from starting.

Exit 0 means functional PASS or performance COLLECTED. Exit 2 marks functional output disagreement. Exit 3 marks a planned stop. Treat any other exit or unconfirmed release as incomplete.
