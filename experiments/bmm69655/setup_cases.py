"""Prepare an isolated copy of the remaining.dmiFu3 historical runner."""

import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "tools/gpu_case.py"
s = p.read_text()
needle = "        args.image,\n        *serv,"
assert s.count(needle) == 1
s = s.replace(
    needle,
    """        "-v", f"{root}/loop.py:/opt/inkling-venv/lib/python3.12/site-packages/vllm/models/inkling2/nvidia/loop.py:ro",
        "-e", "RLT_EXPERIMENT_BMM69655="+os.environ["RLT_EXPERIMENT_BMM69655"],
        args.image,
        *serv,""",
)
p.write_text(s)
p = root / "tools/ops_trace.py"
s = p.read_text()
i = s.index("bmm_orig=torch.bmm")
assert s.rstrip().endswith("torch.bmm=bmm_trace")
p.write_text(
    s[:i]
    + """down_impl=loop_module.controller_down_bmm
def down_trace(*args, **kwargs):
    out=down_impl(*args, **kwargs)
    if blend_marker is not None:
        for j,t in enumerate(out):put(blend_marker[0]+'.down'+str(j),t)
    return out
loop_module.controller_down_bmm=down_trace
"""
)
p = root / "tools/reserve-v4.sh"
s = p.read_text()
s = (
    s[: s.index('for job in "${@:4}"')]
    + """
export TRACE_LAYER=1 DEEP=1 FOCUS_START=36 FOCUS_END=38
for flag in 0 1; do
 export RLT_EXPERIMENT_BMM69655=$flag
 for arm in B C; do
  run natural "$arm" --sync --blocks 100 --prompt-length 8 --output-length 88 --live 8
 done
done
"""
)
(root / "model.sh").write_text(s)
