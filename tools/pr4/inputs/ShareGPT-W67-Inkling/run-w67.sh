#!/usr/bin/env bash
# Matched to InferMatrixLab/vllm-rlt benchmarks/run-serving.sh, blob 8cc2eb5.
# Fixed-depth clients only. Runs against a service the operator already started.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: bash run-w67.sh W6|W7 64|256 ARM_LABEL http://localhost:8000 /path/to/inkling-checkpoint" >&2
  exit 2
fi
case "$1" in W6) concurrency=8 ;; W7) concurrency=32 ;; *) exit 2 ;; esac
case "$2" in 64|256) ;; *) exit 2 ;; esac
[[ "$3" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root=$(cd "$(dirname "$0")" && pwd)
corpus=$root/sharegpt-seed0.json
base=${RLT_BENCH_OUTPUT:-bench-results}
dir="$base/$3/$1-$2"
if [[ ${DRY_RUN:-0} != 1 ]]; then
  (cd "$root" && sha256sum --quiet --check SHA256SUMS)
  python "$root/verify.py" --model "$5"
  mkdir -p "$base/$3"
  mkdir "$dir"
fi
for rep in 1 2 3; do
  cmd=(vllm bench serve --backend openai --base-url "${4%/}" --endpoint /v1/completions
    --model "$5" --tokenizer "$5" --tokenizer-mode inkling --served-model-name inkling
    --seed 0 --temperature 0 --num-warmups 8 --max-concurrency "$concurrency"
    --request-rate inf --num-prompts "$2" --percentile-metrics ttft,tpot,itl
    --metric-percentiles 50,95,99 --save-result --save-detailed --result-dir "$dir"
    --result-filename "$1-$2-$3-$rep.json" --dataset-name sharegpt --dataset-path "$corpus"
    --sharegpt-output-len 512 --no-oversample)
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
done
