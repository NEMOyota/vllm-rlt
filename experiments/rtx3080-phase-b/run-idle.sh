#!/bin/bash
set -euo pipefail
lab=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?set absolute local checkpoint path}"
: "${NATIVE_IMAGE:=inkling-native:0.35.0rc0-sm86-rsz7yh-dev}"
export NATIVE_IMAGE MODEL_DIR
run=$(mktemp -d "${RUN_PARENT:-$PWD}/rlt-padding.XXXXXX")
cd "$run"
cp "$lab"/*.py "$lab"/{plugin.tgz,phase-a-source.tgz,Dockerfile,azure-first.csv,inputs.json,commit.txt,fixed-kv.sh} .
suf=${PWD##*.};suf=${suf,,};im="inkling-plugin:phase-b-$suf"
mkdir src;tar xzf plugin.tgz -C src
docker build --network none -f Dockerfile -t "$im" . >build.log 2>&1
docker image inspect "$im" -f '{{.Id}}' >image-id.txt
nvidia-smi -q >hardware.txt;nvidia-smi topo -m >topology.txt
active=''
finish_arm(){ if [[ -n $active ]];then docker logs "$active" >"$arm/engine.log" 2>&1 || true;docker stop -t 25 "$active" >/dev/null || true;active='';fi; }
trap finish_arm EXIT
for arm in ${ARMS:-t2sparse t2dense t2native t2sync t2cost t2pressure t4dense t4sparse t4native t4sync t4cost t4pressure};do
 tp=${arm:1:1}
 if [[ $tp == 2 ]];then devices=${TP2_GPUS:-2,3};elif [[ $tp == 4 ]];then devices=${TP4_GPUS:-0,1,2,3};else exit 2;fi
 gpu='"device='"$devices"'"'
 mkdir "$arm";mkdir "$arm/cache"
 sizes='1,2,4,8,16,32,64,128';on=true;limit=128
 [[ $arm != *dense ]] || sizes=$(seq -s, 1 128)
 if [[ $arm == *cost ]];then sizes='1,2,3,4,5,7,8,9,12,16,17,24,32,33,48,64';limit=64;fi
 flags=(--max-model-len 4608)
 if [[ $arm == *pressure ]];then flags=(--kv-cache-memory-bytes 2300000000 --max-model-len 1152);limit=64;fi
 schedule=(--async-scheduling --scheduler-cls audit_sched.AuditScheduler)
 if [[ $arm == *sync ]];then schedule=(--no-async-scheduling);fi
 pluginflags=(-e VLLM_PLUGINS=rlt);app=("$im" vllm-rlt);worker=observer.Observer
 addconfig=(--additional-config '{"rlt_tp_decode_padding":true}')
 if [[ $arm == *native ]];then
   pluginflags=(-e VLLM_PLUGINS=);app=("$NATIVE_IMAGE" vllm);worker=native_b.Native
   schedule=(--async-scheduling);addconfig=()
 fi
 prof=0;[[ $arm != *cost ]] || prof=1
 graph='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":['"$sizes"']}'
 active="phaseb-$suf-$arm";date +%s >"$arm/start"
 docker run -d --name "$active" --gpus "$gpu" --shm-size=8g -p 127.0.0.1::8000 -v "${MODEL_DIR:?}:/model:ro" -v "$PWD/$arm/cache:/cache" -v "$PWD:/lab:ro" -v "$PWD/$arm:/data" -e XDG_CACHE_HOME=/cache -e PYTHONPATH=/lab -e HF_HUB_OFFLINE=1 -e VLLM_SERVER_DEV_MODE=1 -e PHASEB_EVENTS="$prof" "${pluginflags[@]}" "${app[@]}" serve /model --language-model-only --served-model-name inkling --tensor-parallel-size "$tp" --dtype bfloat16 --max-num-seqs "$limit" --max-num-batched-tokens 512 --no-enable-prefix-caching --gpu-memory-utilization 0.90 --seed 0 --generation-config vllm "${schedule[@]}" --worker-extension-cls "$worker" --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' "${addconfig[@]}" --compilation-config "$graph" "${flags[@]}" >"$arm/id"
 docker port "$active" 8000/tcp |head -1 >"$arm/endpoint";url=http://$(cat "$arm/endpoint")
 for i in {1..600};do curl -fsS --max-time 1 "$url/health" >/dev/null 2>&1 && break;[[ $(docker inspect -f '{{.State.Running}}' "$active") == true ]] || break;sleep 2;done
 if curl -fsS --max-time 3 "$url/health";then
 date +%s >"$arm/ready"
 python3 client-b.py "$arm" >"$arm/client.log" 2>&1 || echo "client failure $arm" >> errors.log
 else echo "startup failure $arm" >> errors.log;fi
 finish_arm
done
