#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")/.." && pwd)
for arg in "$@"; do
  if [[ $arg == --dry-run || $arg == --help ]]; then exec python3 "$kit/runner.py" "$@"; fi
done
(cd "$kit" && sha256sum --quiet -c manifest/SHA256SUMS)
local_root=/opt/rlt-runtime
[[ -x $local_root/venv/bin/python ]] || { echo "Restore SSD runtime with bootstrap-local.sh first." >&2; exit 2; }
source "$local_root/scripts/bootstrap.sh"
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
# Copy only the suite, once per content digest. Never import worker modules over FUSE.
digest=$(sha256sum "$kit/manifest/SHA256SUMS" | cut -d' ' -f1)
target="$local_root/qualification/$digest"
mkdir -p "$local_root/qualification"
(
  flock -x 9
  if [[ ! -d $target ]]; then
    stage=$(mktemp -d "$local_root/qualification/.stage-XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    cp -a "$kit/." "$stage/"
    (cd "$stage" && sha256sum --quiet -c manifest/SHA256SUMS)
    mv -T "$stage" "$target"
  fi
) 9>"$local_root/qualification/install.lock"
(cd "$target" && sha256sum --quiet -c manifest/SHA256SUMS)
exec "$local_root/venv/bin/python" "$target/runner.py" "$@"
