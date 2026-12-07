#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
old=/home/nemo/experiments/rlt-tp-padding.Mo1Jfk
native=inkling-tp2-rsz7yh
plugin=rlt-tp2-4uqsvg-stage-plugin
suf=${PWD##*.};suf=${suf,,}
mkdir -p src;tar xzf plugin.tgz -C src
cp "$old"/{legacy-client.py,inputs.json,wave.py} .
cp "$old/Dockerfile" .
im="inkling-plugin:phase-b-$suf"
docker build --network none --pull=false -t "$im" -f Dockerfile src/.. > build.log 2>&1
docker image inspect "$im" -f '{{.Id}}' >image-id.txt
nvidia-smi -q >hardware.txt;nvidia-smi topo -m >topology.txt
oldport=$(docker port "$native" 8000/tcp |head -1|cut -d: -f2)
np=0;pp=0;active=''
idle(){ curl -fsS "http://127.0.0.1:$1/metrics"|awk '/^vllm:num_requests_(running|waiting)\{/{n++;if($NF!=0)busy=1}END{exit(n<2||busy)}'; }
finish_arm(){ if [[ -n $active ]]; then docker logs "$active" >"$arm/engine.log" 2>&1 || true;docker stop -t 25 "$active" >/dev/null || true;active='';fi; }
restore(){
 set +e
 finish_arm
 if [[ $np = 1 ]];then
 docker start "$native"
 newport=$(docker port "$native" 8000/tcp |head -1|cut -d: -f2)
 if [[ $newport != "$oldport" ]];then
 docker run -d --name "phaseb-relay-$suf" --network host --read-only --cap-drop ALL --user 65534:65534 --restart unless-stopped -v /home/nemo/experiments/rlt-multitp.Bmzm3X/restore.py:/restore.py:ro "$(docker inspect -f '{{.Image}}' "$native")" python /restore.py "$oldport" "$newport"
 fi;fi
 if [[ $pp = 1 ]];then docker start "$plugin";fi
 for p in 32769 32777;do
 for i in {1..180};do curl -fsS --max-time 2 "http://127.0.0.1:$p/health" >/dev/null 2>&1 && break;sleep 2;done
 curl -fsS --max-time 40 -H 'Content-Type: application/json' -d '{"model":"inkling","prompt":"Hello","max_tokens":4,"ignore_eos":true,"return_token_ids":true}' "http://127.0.0.1:$p/v1/completions" >"restored-$p.json"
 done
}
idle 32769;idle 32777
trap restore EXIT
docker stop -t 25 "$plugin" >/dev/null;pp=1
for arm in ${ARMS:-t2sparse t2dense t2native t2sync t2cost t2pressure t4dense t4sparse t4native t4sync t4cost t4pressure};do
 tp=${arm:1:1};gpu='"device=2,3"'
 if [[ $tp == 4 ]];then
 gpu='"device=0,1,2,3"'
 if [[ $np = 0 ]];then idle 32769;docker stop -t 25 "$native" >/dev/null;np=1;fi;fi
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
   pluginflags=(-e VLLM_PLUGINS=);app=(inkling-native:0.35.0rc0-sm86-rsz7yh-dev vllm);worker=native_b.Native
   schedule=(--async-scheduling);addconfig=()
 fi
 prof=0;[[ $arm != *cost ]] || prof=1
 graph='{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[16,64,128],"decode_cudagraph_capture_request_sizes":['"$sizes"']}'
 active="phaseb-$suf-$arm";date +%s >"$arm/start"
 docker run -d --name "$active" --gpus "$gpu" --shm-size=8g -p 127.0.0.1::8000 -v /home/nemo/models/TML-d24-varloop-research/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2:/model:ro -v "$PWD/$arm/cache:/cache" -v "$PWD:/lab:ro" -v "$PWD/$arm:/data" -e XDG_CACHE_HOME=/cache -e PYTHONPATH=/lab -e HF_HUB_OFFLINE=1 -e VLLM_SERVER_DEV_MODE=1 -e PHASEB_EVENTS="$prof" "${pluginflags[@]}" "${app[@]}" serve /model --language-model-only --served-model-name inkling --tensor-parallel-size "$tp" --dtype bfloat16 --max-num-seqs "$limit" --max-num-batched-tokens 512 --no-enable-prefix-caching --gpu-memory-utilization 0.90 --seed 0 --generation-config vllm "${schedule[@]}" --worker-extension-cls "$worker" --hf-overrides '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}' "${addconfig[@]}" --compilation-config "$graph" "${flags[@]}" >"$arm/id"
 docker port "$active" 8000/tcp |head -1 >"$arm/endpoint";url=http://$(cat "$arm/endpoint")
 for i in {1..600};do curl -fsS --max-time 1 "$url/health" >/dev/null 2>&1 && break;[[ $(docker inspect -f '{{.State.Running}}' "$active") == true ]] || break;sleep 2;done
 if curl -fsS --max-time 3 "$url/health";then
 date +%s >"$arm/ready"
 python3 client-b.py "$arm" >"$arm/client.log" 2>&1 || echo "client failure $arm" >> errors.log
 else echo "startup failure $arm" >> errors.log;fi
 finish_arm
done
