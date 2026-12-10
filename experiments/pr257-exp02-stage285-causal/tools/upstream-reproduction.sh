#!/usr/bin/env bash
# Uses the same bounded worker and the pre-PR scheduler on four reserved GPUs.
set -euo pipefail
run=${1:?prepared directory containing tools, base and caches}
: "${FROZEN_DIR:?set to the Exact 5 baseline data directory}"
: "${MODEL:?set to Inkling checkpoint path}"
cd "$run"
test -d base/vllm_rlt
# Create a separate tools directory in this dedicated upstream run. Changes below
# affect the diagnostic harness. The archived source in base is read-only.
python3 - <<'PY'
from pathlib import Path
p=Path('tools/gpu_case.py')
s=p.read_text().replace('if args.arm == "B" else [1, 2, 4, 8]', 'if args.arm in ("B","U") else [1, 2, 4, 8]')
p.write_text(s)
p=Path('tools/boundary.py')
p.write_text(p.read_text().replace("required=step.requires_tp_replay","required=getattr(step, 'requires_tp_replay', False)"))
PY
for controls in 0 1; do
  DELAY_CONTROLS=$controls TRACE_LAYER=1 CONTROL_LENGTH=8 python3 tools/gpu_case.py natural U \
    --sync --blocks 168 --prompt-length 8 --output-length 88 --live 8 --root "$run" \
    --model "$MODEL" --image inkling-plugin:phase-b-53dstg --devices 0,1,2,3
done
