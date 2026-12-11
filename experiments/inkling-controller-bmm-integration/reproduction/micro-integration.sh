set -eu
r=$PWD
docker run --rm --gpus '"device=2,3"' -e PYTHONPATH=/src:/exp -e VLLM_PLUGINS= -v "$r/standalone:/src:ro" -v "$r:/exp" -v "$r/../remaining.dmiFu3/raw-tp2:/raw:ro" -v "$r/../bmm69655.b1miNX/out:/reference:ro" -w /exp --entrypoint bash inkling-plugin:phase-b-53dstg -ec '
python -c "from vllm import _version; print(_version.__commit_id__)"
for k in K0 K4;do python replay.py $k; done
python - <<PY
import torch
for i in (0,1):
 a,b=[torch.load(f"{d}/K4-r{i}.pt",weights_only=True) for d in ("out","/reference")]
 assert a.keys()==b.keys() and all(torch.equal(a[k].view(torch.int16),b[k].view(torch.int16)) for k in a)
print("K4 archived bit pattern PASS")
PY
python semantics.py
python shapes-v2.py
'
