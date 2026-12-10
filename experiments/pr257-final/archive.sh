#!/usr/bin/env bash
# Requires the accepted RTX image locally. Run after the final service restoration.
set -euo pipefail
raw=$(realpath "${1:?archive root}")
report=$(cd "$(dirname "$0")" && pwd)
release=$(mktemp -d "$raw/release.XXXXXX")
target="$release/evidence"
image=inkling-plugin:phase-b-53dstg
run_python() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$raw:$raw:rw" -v "$report:/qualification:ro" \
    --entrypoint python "$image" "$@"
}
run_python /qualification/export_results.py "$raw" "$target"
mkdir "$target/report"
cp "$report"/*.md "$report"/QUALIFICATION-{MATRIX.csv,MANIFEST.json} "$target/report/"
cp -r "$report/evidence" "$target/report/evidence"
# Preserve actual GPU allocation, commands, exits and service restoration receipts.
mkdir "$target/reservations"
for location in "$raw"/reservation-*/; do
  dest="$target/reservations/$(basename "$location")"
  mkdir "$dest"
  for entry in cases.exit cases.log restore.rc restoration.log frozen-blocks sync-frozen-blocks sync-frozen-plan.json case-failures restored-*.json; do
    for file in "$location"/$entry; do
      [[ ! -f "$file" ]] || cp "$file" "$dest/"
    done
  done
done
run_python /qualification/seal_evidence.py "$raw" "$target" "$target/report"
(cd "$target" && sha256sum --check --quiet SHA256SUMS)
(cd "$release" && tar czf PR257-FINAL-EVIDENCE.tgz evidence && sha256sum PR257-FINAL-EVIDENCE.tgz > PR257-FINAL-EVIDENCE.tgz.sha256 && sha256sum -c PR257-FINAL-EVIDENCE.tgz.sha256)
echo "$release"
