# P17 · Two-node GLM-5.4 smoke test

P17 exercises TP8 × DP2 × EP16 with one local TP group per host and one
expert group across both hosts. One internal frontend routes requests by
DP rank. Its peer runs headless. Both share one model session for all six
cases. No HTTP server or dataset is needed.

## Run

Use two trusted hosts on a private fabric with eight idle 910B3 devices
each. Each host needs the same running host-network `glm54` container,
`/home/extra` mounted read-write at `/models`, and W4A8 weights at
`/models/GLM-5.4-Flash`. Allow rendezvous on 18231 and 18233 plus runtime
dynamic ports. Wait for any P16.5 jobs to release both hosts first.

Run this command on **both hosts** within five minutes, keeping the same
address order. Use host IPs. Each launcher detects its own rank.

```bash
python3 -B P17.pyz "$HEAD_IP" "$PEER_IP"
```

Build the standalone archive from a clean product checkout with
`python3 -B experiments/glm54_hybrid/build_p17.py`. It contains the RLT
product tree from `f724e46`, the launcher and the plugin metadata source.
For the unpacked checkout under the shared mount, use
`python3 -B experiments/glm54_hybrid/host.py "$HEAD_IP" "$PEER_IP"`.
Use the same format on both hosts.

The default smoke run skips the earlier elastic communications probe.
Before loading, both nodes compare the archive digest or checkout revision,
image ID, model config, quantization description, weight index and shard
sizes. Individual weight tensors are not hashed. Each host checks the
experiment locks, 8078, 18123, 18231–18233 and local device occupancy.

## Evidence

The session uses async scheduling, automatic INT8 KV sizing at 0.96,
eager prefill and four stages with six decode widths each. It verifies
the 16 worker identities, topology, graph inventories and local KV capacities.
The cases run in this order.

| Case | Evidence |
| --- | --- |
| solo | DP0 active, DP1 joins expert collectives with idle rows |
| balanced | One identical request on each replica |
| skew | Three concurrent requests of 127/128/129 tokens on DP0, one on DP1 |
| tail | A short request on DP0 and 2049 tokens on DP1. Check whether Prelude sees the final single-token chunk in eager mode |
| reverse | DP1 active, DP0 idle |
| repeat | Repeat solo on DP0 after switching roles |

Each stage reports [total replays, idle replays, live rows] for a TP lane.
Idle Core joins both physical passes through its final cycle. Mismatched
replay counts or a missing tail observation mark the report REVIEW after all
cases. Output hash comparisons are diagnostic and do not stop the run.
Timings are single observations for debugging. This run does not measure
link capacity, qualify performance or exercise PD transfer.

Each launcher prints a local WORK directory. Keep its console log and
per-rank snapshots on the host. Return both `feedback.json` files with
their respective node labels. They contain a shared case summary and local
exit and device information. Measurements, teardown and device release are
reported separately. On success both launchers print `P17_DONE`,
`SESSION_LOADS=1`, `RELEASE=PASS` and `LAUNCHER_EXIT=0`.

To stop, create an empty `STOP` in this run's WORK on both hosts. The
supervisor targets its own process group. If execution fails, keep partial
results and report the first actionable error, rank and phase from the
local log. Avoid forwarding addresses or raw logs.
