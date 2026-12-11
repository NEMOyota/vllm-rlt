set -euo pipefail
r=$1; cd "$r"
model=/home/nemo/models/TML-d24-varloop-research/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2
kit="$r/tools/experiments/h100-tp2-qualification"
mkdir -p "$r/serving"
cd "$r/serving"
for f in "$kit"/history/*;do [[ -e ${f##*/} ]] || ln -s "$f" .;done
for rep in 0 1 2;do
 case "$rep" in 0) order="C0 CH C1";; 1) order="C1 C0 CH";; 2) order="CH C1 C0";; esac
 for budget in fixed memory; do
 for arm in $order;do
  dir=$budget-$arm-$rep; src=$r/combined; [[ $arm != CH ]] || src=$r/historical-control; bi=true; [[ $arm != C0 ]] || bi=false
  mkdir "$dir"; sizes=1,2,4,8,16,32,64,128; on=false
  case $arm in B*) sizes=$(seq -s, 1 128);; C*) on=true;; esac
  graph='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":['"$sizes"']}'
  flags=(); [[ $budget != fixed ]] || flags=(--no-enable-extensible-kv-cache --kv-cache-memory-bytes 4000000000 --num-gpu-blocks-override 3072)
  cmd=(docker run -d --gpus '"device=2,3"' --shm-size=8g -p 127.0.0.1::8000 -v "$model:/model:ro" -v "$src:/src:ro" -v "$r:/exp:ro" -v "$kit:/kit:ro" -v "$PWD/$dir:/data" -v "$r/cache:/cache" -v "$r/kernel-cache/flashinfer:/root/.cache/flashinfer" -v "$r/kernel-cache/.humming:/root/.humming" -e XDG_CACHE_HOME=/cache -e HF_HUB_OFFLINE=1 -e 'QUAL_JOB={}' -e QUAL_DATA=/data -e VLLM_PLUGINS=rlt -e PHASEB_EVENTS=0 -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src:/exp:/kit:/kit/history inkling-plugin:phase-b-53dstg vllm-rlt serve /model --language-model-only --served-model-name inkling --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4608 --max-num-seqs 128 --max-num-batched-tokens 512 --no-enable-prefix-caching --gpu-memory-utilization 0.90 --seed 0 --generation-config vllm --async-scheduling --worker-extension-cls plugin_probe.Plugin --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' --additional-config '{"rlt_tp_decode_padding":'"$on"',"rlt_inkling_batch_invariant_bmm":'"$bi"'}' --compilation-config "$graph" "${flags[@]}")
  printf '%q ' "${cmd[@]}" > "$dir/argv.sh"
  date +%s.%N >"$dir/start"; id=$("${cmd[@]}")
  trap 'docker logs "$id" >"$dir/engine.log" 2>&1; docker rm -f "$id" >/dev/null' EXIT
  docker port "$id" 8000/tcp |head -1 > "$dir/endpoint"
  url=http://$(cat "$dir/endpoint")
  for i in {1..500}; do curl -fs --max-time 1 "$url/health" >/dev/null && break; [[ $(docker inspect -f '{{.State.Running}}' "$id") == true ]]; sleep 2;done
  curl -fs "$url/health" >/dev/null
  date +%s.%N >"$dir/healthy"; nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 1 >"$dir/gpu.csv" & monitor=$!
  python3 "$r/serving-perf.py" "$dir" || { kill "$monitor"; exit 1; }
  kill "$monitor"
  docker logs "$id" >"$dir/engine.log" 2>&1; docker rm -f "$id" >/dev/null
  trap - EXIT
 done
done

done
