#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
out=${1:?new private kit directory}
mkdir "$out"
kitrev=ddd9603bf4237c38d3086e5b0942ce02325402d4
prefix=experiments/h100-tp2-qualification
git -C "$repo" archive "$kitrev" "$prefix" | tar x -C "$out" --strip-components=2
(cd "$out" && patch --batch --fuzz=0 -p1 < "$here/h100-tp4.patch")
python3 - "$repo" "$out" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
repo, out = map(Path, sys.argv[1:])
path = out/'manifest/tp-padding.json'
fields = json.loads(path.read_text())
sha = '8388958292cc0fad05e630ef9bfb8dc3550108a2'
for name in fields:
    fields[name] = hashlib.sha256(subprocess.check_output(['git','-C',repo,'show',f'{sha}:{name}'])).hexdigest()
path.write_text(json.dumps(fields, indent=2))
PY
cp "$here"/{gpu_client,async_wave,lifecycle_probe,verify_trace,state_wave,cancel_worker,matched_recovery}.py "$out/"
