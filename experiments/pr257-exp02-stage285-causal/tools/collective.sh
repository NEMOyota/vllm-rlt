set -eu
r=$1
label=${4:-collective}; opts=()
if [[ "$label" == collective-one-channel ]]; then opts=(-e NCCL_MAX_NCHANNELS=1); fi
o=$(mktemp -d "$r/$label.XXXXXX"); chmod 777 "$o"
docker run --rm "${opts[@]}" --gpus '"device=0,1,2,3"' --shm-size=2g -e VLLM_PLUGINS= -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,TUNING -v "$r:$r:ro" -v "$o:$o" --entrypoint torchrun inkling-plugin:phase-b-53dstg --standalone --nproc-per-node=4 "$r/collective.py" "$r" "$o" "$2" "$3" >"$o/replay.log" 2>&1
