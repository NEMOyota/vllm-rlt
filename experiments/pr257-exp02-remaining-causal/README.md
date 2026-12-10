# EXP02 remaining causal diagnostics

The TP2 and TP4 runs use the same immutable model and vLLM/RLT revisions as the Stage 285 archive. The experiment host is `nemo-server:/home/nemo/experiments/remaining.dmiFu3`. Raw tensor snapshots and original launch arguments are in each attempt's `runs/<case>/<attempt>/data/` and `argv.json`. Only diagnostic tools and compact evidence belong on this branch.

Prepare an isolated run directory with the historical `experiments/pr257-final/prepare-rtx.sh` and Stage 285 prerequisites, including the matching 3080 Docker image, warmup caches and checkpoint. Copy the Python and shell tools from this directory into the run directory, and the following tools into its `tools/` subdirectory: boundary.py, gpu_case.py, gpu_client.py, import_state.py, ops_trace.py, recovered.py, ownership_witness.py and reserve.sh. Keep the original qualification kit for the scheduler/worker entry points and request generator. Use a host with the two named services and original port mappings only if using reserve.sh; it drains and restores those services. The programs in tools/ can also be invoked directly on four reserved GPUs.

```bash
cd "$RUN"
bash tools/reserve.sh "$RUN" 2 run B:1 C:1 L100:1 L384:1 U:1 V384:1
bash tools/reserve.sh "$RUN" 2 run B:0 L384:0 C:0 B:0 L384:0 C:0 B:0 L384:0 C:0
bash tools/reserve.sh "$RUN" 4 run B:1 C:1 L100:1 U:1 V100:1
```

B and C use the historical request plan, six or three target rows, with padding off/on. `L<blocks>` creates a real exact-large control and imports the target cache histories. U and V select the earlier upstream code for the small and large arms. The last number toggles operator recording. Admission, true inputs, expert ownership and pass boundaries must be checked before comparing outputs. Rejected attempts stay in the ledger. An independently booted bounded worker exits deliberately after its final snapshot; completed generations are evaluated from the historical free-wave record only.

After the TP4 operator witnesses, the three arms are restarted independently three times each with operator taps disabled. The stage hash, allocation observer and recovery capture remain active. Run the offline pair analyses with `bash close.sh "$RUN" 2` and `bash close.sh "$RUN" 4`. `entry-metadata.py`, `first-triangle.py` and `recompute-diff.py` read raw worker outputs in the matching PyTorch environment. The two CPU-only release helpers are `summarize.py` and `finalize-evidence.py`.

For each case, `small-padded`, `small-large` and `padded-large` index the candidate comparisons. `operators.csv` reports per-rank, per-request, per-stage and per-layer numerical metrics. `first.json` contains the first ten unequal observations in execution order. `first-operator-triangle.json` compares the actual indices and values at the identified operator. `prestate.json` uses logical request/position keys, so allocator renumbering in the restored control does not change the comparison. The tensor index and run ledger point to the original dump and engine command for every accepted witness.

To obtain the original operands directly from the experiment host:

```bash
scp nemo-server:/home/nemo/experiments/remaining.dmiFu3/TP2-RAW-FIRST-OPERATOR.tgz .
scp nemo-server:/home/nemo/experiments/remaining.dmiFu3/TP4-RAW-FIRST-OPERATOR.tgz .
```

The portable raw bundles include the operands for the first affected layer; `runs/<case>/<attempt>/data` on the host additionally retains complete entry snapshots, rank-local metadata and the wider traced interval. `SHA256SUMS` covers the compact deliverable; the separate files are identified in `raw-archives.json`.
