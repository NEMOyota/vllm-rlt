#!/bin/bash
# Run only after the dedicated pressure instance has finished and released its GPUs.
set -euo pipefail
cd "$(dirname "$0")"
tp=${1:?2 or 4}
[[ $tp == 2 || $tp == 4 ]]
suf=${PWD##*.};suf=${suf,,}
im="inkling-plugin:phase-b-$suf"; gpu='"device=2,3"'
devices=${TP2_GPUS:-2,3}; [[ $tp == 2 ]] || devices=${TP4_GPUS:-0,1,2,3}; gpu='"device='"$devices"'"'
active=''
finish_arm(){ if [[ -n $active ]];then docker logs "$active" >"$arm/engine.log" 2>&1 || true;docker stop -t 25 "$active" >/dev/null || true;active='';fi; }
trap finish_arm EXIT
base_src="$PWD/phase-a-build"
if [[ ! -e $base_src/src ]];then
 mkdir -p "$base_src/src";tar xzf phase-a-source.tgz -C "$base_src/src";cp Dockerfile "$base_src/"
fi
docker build --network none --pull=false -t "inkling-plugin:phase-a-control-$suf" "$base_src" >"phase-a-build-tp$tp.log" 2>&1
if [[ $tp == 2 && -d t4forced && ! -d t4force-detail ]];then
 ONLY_FORCE_DETAIL=1 bash fixed-kv.sh 4
fi
kinds=(forced sparse dense native reference)
[[ $tp != 2 ]] || kinds=(recheck pressurecheck "${kinds[@]}")
[[ ${ONLY_FORCE_DETAIL:-0} != 1 ]] || kinds=(detail)
[[ ${ONLY_CANCEL_VALIDATION:-0} != 1 ]] || kinds=(cancel)
for kind in "${kinds[@]}"; do
 arm=t${tp}fixed${kind}
 [[ $kind != reference ]] || arm=reference-fixed-tp$tp
 [[ $kind != recheck ]] || arm=t${tp}cost-repeat
 [[ $kind != cancel ]] || arm=t${tp}cancel-control
 [[ $kind != detail ]] || arm=t${tp}force-detail
 [[ $kind != forced ]] || arm=t${tp}forced
 [[ $kind != pressurecheck ]] || arm=t${tp}pressure-repeat
 mkdir "$arm";mkdir "$arm/cache"
 sizes='1,2,4,8,16,32,64,128';on=true;limit=128
 [[ $arm != *dense ]] || sizes=$(seq -s, 1 128)
 if [[ $arm == *cost ]];then sizes='1,2,3,4,5,7,8,9,12,16,17,24,32,33,48,64';limit=64;fi
 flags=(--max-model-len 4608 --no-enable-extensible-kv-cache --kv-cache-memory-bytes 4000000000 --num-gpu-blocks-override 3072)
 if [[ $arm == *pressure ]];then flags=(--kv-cache-memory-bytes 2300000000 --max-model-len 1152);limit=64;fi
 schedule=(--async-scheduling --scheduler-cls audit_sched.AuditScheduler)
 if [[ $arm == *sync ]];then schedule=(--no-async-scheduling);fi
 pluginflags=(-e VLLM_PLUGINS=rlt);app=("$im" vllm-rlt);worker=observer.Observer
 addconfig=(--additional-config '{"rlt_tp_decode_padding":true}')
 if [[ $arm == *native ]];then
   pluginflags=(-e VLLM_PLUGINS=);app=("${NATIVE_IMAGE:-inkling-native:0.35.0rc0-sm86-rsz7yh-dev}" vllm);worker=native_b.Native
   schedule=(--async-scheduling);addconfig=()
 fi
 if [[ $kind == reference ]];then app=("inkling-plugin:phase-a-control-$suf" vllm-rlt);fi
 if [[ $kind == pressurecheck ]];then flags=(--kv-cache-memory-bytes 2300000000 --max-model-len 1152);limit=64;fi
 if [[ $kind == forced || $kind == detail ]];then schedule=(--async-scheduling --scheduler-cls audit_sched.ForceAuditScheduler);fi
 if [[ $kind == cancel ]];then schedule=(--no-async-scheduling --scheduler-cls audit_sched.GateSyncScheduler);fi
 prof=0;[[ $arm != *cost ]] || prof=1
 if [[ $kind == recheck ]];then sizes='1,2,3,4,5,7,8,9,12,16,17,24,32,33,48,64';limit=64;flags=(--max-model-len 4608);prof=1;fi
 graph='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":['"$sizes"']}'
 active="phaseb-$suf-$arm";date +%s >"$arm/start"
 docker run -d --name "$active" --gpus "$gpu" --shm-size=8g -p 127.0.0.1::8000 -v "${MODEL_DIR:-/home/nemo/models/TML-d24-varloop-research/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2}:/model:ro" -v "$PWD/$arm/cache:/cache" -v "$PWD:/lab:ro" -v "$PWD/$arm:/data" -e XDG_CACHE_HOME=/cache -e PYTHONPATH=/lab -e HF_HUB_OFFLINE=1 -e VLLM_SERVER_DEV_MODE=1 -e PHASEB_EVENTS="$prof" "${pluginflags[@]}" "${app[@]}" serve /model --language-model-only --served-model-name inkling --tensor-parallel-size "$tp" --dtype bfloat16 --max-num-seqs "$limit" --max-num-batched-tokens 512 --no-enable-prefix-caching --gpu-memory-utilization 0.90 --seed 0 --generation-config vllm "${schedule[@]}" --worker-extension-cls "$worker" --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' "${addconfig[@]}" --compilation-config "$graph" "${flags[@]}" >"$arm/id"
 docker port "$active" 8000/tcp |head -1 >"$arm/endpoint";url=http://$(cat "$arm/endpoint")
 for i in {1..600};do curl -fsS --max-time 1 "$url/health" >/dev/null 2>&1 && break;[[ $(docker inspect -f '{{.State.Running}}' "$active") == true ]] || break;sleep 2;done
 if curl -fsS --max-time 3 "$url/health";then
 date +%s >"$arm/ready"
 python3 client-b.py "$arm" >"$arm/client.log" 2>&1 || echo "client failure $arm" >> errors.log
 else echo "startup failure $arm" >> errors.log;fi
 finish_arm
done
