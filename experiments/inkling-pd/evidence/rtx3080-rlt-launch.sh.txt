#!/usr/bin/env bash
set -euo pipefail
role=${1:?usage: serve.sh prefill-or-decode port}
port=${2:?set a loopback port}
: "${MODEL_DIR:?set the local Inkling-2 Mini VarLoop checkpoint path}"
: "${RLT_PD_ROOT:?set the same private shared directory for both instances and the client}"
: "${CUDA_VISIBLE_DEVICES:?select the two GPUs for this instance}"
export RLT_PD_ROLE="$role" VLLM_PLUGINS=rlt
exec vllm-rlt serve "$MODEL_DIR" --host 127.0.0.1 --port "$port" --language-model-only \
  --served-model-name inkling --tensor-parallel-size 2 --dtype bfloat16 --enforce-eager \
  --no-async-scheduling --no-enable-prefix-caching --no-enable-extensible-kv-cache \
  --max-model-len 4608 --max-num-seqs 12 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.89 --seed 0 --generation-config vllm \
  --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' \
  --scheduler-cls vllm_rlt.core.pd.InklingPDScheduler
