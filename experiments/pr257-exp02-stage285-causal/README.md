# Reproduce EXP02 Stage 285

The raw four-rank PyTorch snapshots, full engine logs and individual Docker launch arguments are under `nemo-server:/home/nemo/experiments/stage285.uMSWOU/`. Each successful run contains one `entry-{rank}.pt` and one `post-{rank}.pt` per rank. The entry snapshots contain physical KV backing storage and selected model weights and are distributed separately from this compact report.

From a checkout of this experimental branch, prepare a new directory on the qualification machine. Use the recorded Docker image, weights and existing compatible warmup caches. The wrapper below targets the established two-service installation on nemo-server, including its drain and restore checks.

```bash
set -eu
EXP=$PWD/experiments/pr257-exp02-stage285-causal
HIST=$PWD/experiments/pr257-final
RUN=/home/nemo/experiments/stage285-reproduction-$(date +%s)
bash "$HIST/prepare-rtx.sh" "$RUN"
cp "$EXP"/tools/{boundary,common_state,gpu_client,gpu_case,ops_trace}.py "$RUN/tools/"
cp "$EXP"/tools/reserve.sh "$RUN/tools/"
cp -al /home/nemo/experiments/pr257-final.ml6Bng/kernel-cache "$RUN/kernel-cache"
cd "$RUN"
unset FROZEN_DIR
bash tools/reserve.sh "$RUN" 4 run B:8:0
FROZEN_DIR=$(dirname "$(find "$RUN/runs" -name entry-0.pt -print -quit)")
export FROZEN_DIR
bash tools/reserve.sh "$RUN" 4 run B:delay:0 C:8:0 B:8:0 B:delay:0 C:8:0 B:8:0 B:delay:0 C:8:0 B:8:1 B:delay:1 C:8:1
cp "$EXP"/tools/{analyze-all.sh,run-analysis.sh,analyze.py,summarize.py,consolidate.py,audit_history.py} "$RUN/"
bash analyze-all.sh "$RUN"
python3 consolidate.py "$RUN"
```

`B:8` uses the original eight-request wave and reaches five live rows at the target boundary. `B:delay` submits five targets, then three separate real requests. `C:8` runs the historical wave with genuine required graph padding. The last number enables operator recording. Repetition uses independent service processes. Match the target by logical identity, token position and operation. R2 has an extra earlier scheduling operation. Equality of event indices alone is insufficient.

For independent collective replay, run `bash collective.sh "$RUN" EXACT5_TRACED_ID PADDED8_TRACED_ID` on four idle GPUs with collective.py in the run directory. An optional fourth argument `collective-one-channel` runs the channel-count intervention. See the report for measured backend and limitations.

For the pre-PR control, prepare a second independent run with the same preparation steps. Retain its `base` tree from `704326a`, set `MODEL` and `FROZEN_DIR`, then use `tools/upstream-reproduction.sh` with four reserved GPUs. `tools/verify_package.py <report-directory>` validates the numeric claims using only the exported evidence.

The independent four-rank raw tap bundle contains the original BF16/FP32 tensors from the three instrumented runs (12 PyTorch files, 6.5 MiB). On nemo-server it is `/home/nemo/experiments/stage285.uMSWOU/STAGE285-THREE-ARM-RAW-TAPS.tgz` (SHA-256 `154514945a324c5af0b17510c465af350945dee89468918f18e3741283d85660`). The larger pre-replay snapshots remain under each original run's data directory.
