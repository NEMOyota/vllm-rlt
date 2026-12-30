# Two-node GLM-5.4 smoke test

## P16 network and connector probe

For a single-file deployment, copy `P16.pyz` from the repository root to both
hosts and run `python3 -B P16.pyz "$HEAD_IP" "$PEER_IP"` with Python 3.9 or
newer. Use the same revision on both hosts. The archive contains the probe
sources and needs only the standard library on the host.

For a local inventory, run `python3 -B experiments/glm54_hybrid/p16.py` from
a writable directory on each host. With no arguments this only queries local
HCCN state and NPU topology and saves private reports in a new directory. Read
the LLDP neighbor, chassis and remote port fields in `fabric.local.json` on
site. Absent LLDP details leave the physical topology unresolved. Confirm any
suspected switch with the local network team or a switch port map.

For the active P16 test, use the same two trusted, idle hosts and host-network
containers as below. The model and the product checkout are not needed. The
probe compares its own scripts and the container image ID. Start on both hosts
within five minutes in the same head/peer order.

```bash
python3 -B experiments/glm54_hybrid/p16.py "$HEAD_IP" "$PEER_IP"
```

The launcher uses 18231 and 18232 plus dynamic runtime ports. TCPStore is
for a trusted private fabric only. It exchanges the two nodes' parsed HCCN
inventories. Each host queries only the other node's reported NPU addresses.
The eight rows in `fabric.ping_to_peer` are local card IDs 0–7. Columns are
the peer's cards 0–7. Read `+` as no loss, `~` as partial loss, `-` as total
loss and `?` as unverified. Neither full nor diagonal-only reachability
identifies the wiring. A switched network can have isolated planes.

Check both `feedback.json` files for 8 local HCCL and Gloo passes each, plus
`RELEASE=PASS`, `P16_DONE ENGINE_LOADS=0` and `LAUNCHER_EXIT=0` on both hosts.
An optional plugin import or LLDP gap is recorded separately. HCCL checks
AllReduce and two AllToAll payloads. It does not measure bandwidth, prove a
particular transport, or transfer model KV. The PD report only resolves
connector classes and attempts engine imports. Keep all `*.local.json`,
console logs, addresses and identifiers on site.

## Hybrid model run

This experiment exercises the GLM Ascend backend at TP8 × DP2 × EP16. It
starts one internal DP frontend, one headless peer and no HTTP server.
The checkout embeds the product revision. A shallow clone is sufficient.
Use two trusted hosts on a private fabric, each with an idle eight-device
910B3 node, the same host-network `glm54` container image, and
`/home/extra` mounted read-write at `/models`. The data and control plane
must support HCCL, Gloo and vLLM rendezvous. Reserve TCP 18231–18233 and
allow the runtime's dynamic ports between the hosts.

Run the following on **both** hosts within five minutes of each other.
Use the same order of addresses. The launcher picks the local node by IP.
Run in a persistent terminal and keep the checkout under
`/home/extra/glm54_work`.

```bash
python3 -B experiments/glm54_hybrid/host.py "$HEAD_IP" "$PEER_IP" smoke
```

Use `link` for just the weight-free 16-rank AllReduce and AllToAll checks.
The `smoke` mode already includes both. It compares the Git revision,
image ID, model config, quantization description, weight index and shard
sizes on both nodes. These checks do not hash individual weight tensors.
The W4A8 checkpoint must be present at `/models/GLM-5.4-Flash` on both.

After the link check each node loads once with async scheduling, automatic
INT8 KV sizing at 0.96 utilization, eager prefill and six decode widths.
The leader verifies all 16 workers and runs a single request on DP0, skewed
traffic, a 2049-token prompt alongside a short request and a repeat on DP1.
Inspect the observed tail shape separately before attributing a result to
the one-token path. This is a functional test, not a performance comparison.

The printed WORK directory holds local logs, host status and the exit code.
To stop, create an empty file named `STOP` there. The supervisor checks
between polls and notifies the peer. It never stops the container or other jobs.
Check `PR3_DONE`, `RELEASE=PASS` and `LAUNCHER_EXIT=0` on both hosts.
Return both `host.json` files and the leader's `feedback.json`. Each
stage reports [total replays, idle replays, live rows] for one TP lane,
with any intra-replica disagreement listed in issues. An idle Core joins
both physical expert passes via its final cycle. Output digest drift is
reported separately. A missing or unexpected replay is marked REVIEW
without discarding subsequent measurements. If a process failed, keep its
local `console.log` and report the first actionable error with rank and phase.
