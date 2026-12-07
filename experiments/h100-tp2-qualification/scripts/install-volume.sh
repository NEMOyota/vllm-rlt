#!/usr/bin/env bash
# Run on a host which has the existing Runpod Network Volume.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
volume=${1:-/workspace}
mountpoint -q "$volume" && [[ -d "$volume/archives/rlt" || -d "$volume/environments/h100-venv" ]] || { echo "Existing H100 volume not found: $volume" >&2; exit 2; }
(cd "$src" && sha256sum --quiet -c manifest/SHA256SUMS)
hash=$(sha256sum "$src/manifest/SHA256SUMS"|cut -d' ' -f1)
parent="$volume/tools/pr257"
mkdir -p "$parent"
dest="$parent/$hash"
if [[ ! -d $dest ]]; then
  stage=$(mktemp -d "$parent/.upload-XXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  cp -a "$src/." "$stage/"
  (cd "$stage" && sha256sum --quiet -c manifest/SHA256SUMS)
  mv -T "$stage" "$dest"
fi
(cd "$dest" && sha256sum --quiet -c manifest/SHA256SUMS)
echo "bash $dest/scripts/qualify-tp2.sh --profile core"
