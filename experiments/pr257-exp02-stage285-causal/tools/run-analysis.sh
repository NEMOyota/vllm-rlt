set -eu
r=$1; h=$2
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$r:$r" -v "$h:$h:ro" --entrypoint python inkling-plugin:phase-b-53dstg "$r/analyze.py" "$r" "$h"
