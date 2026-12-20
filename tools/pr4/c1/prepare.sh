#!/usr/bin/env bash
# Run with an existing Plugin2 checkout and a new, empty destination path.
set -euo pipefail
if [[ $# != 2 || -e "$2" ]]; then
    echo 'Usage: bash prepare.sh EXISTING_PLUGIN2_REPO NEW_OUTPUT_DIR' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
python3 -B "$here/../materialize.py" "$1" "$2"
for folder in h100 tools plans; do
    cp "$here"/"$folder"/* "$2"/"$folder"/
done
# Restore the exact measured runner, including its two final empty lines.
printf '\n\n' >>"$2"/h100/runner.py
cp "$here"/MEASURED-SHA256SUMS "$2"/
cd "$2"
sha256sum --quiet -c MEASURED-SHA256SUMS
python3 -B h100/c1.py dry
