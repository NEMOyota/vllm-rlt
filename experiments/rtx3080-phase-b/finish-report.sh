#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 aggregate.py
docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint python -v "$PWD:/lab" -w /lab "$(cat image-id.txt)" states-b.py
docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint python -e OPENBLAS_NUM_THREADS=1 -v "$PWD:/lab" -w /lab "$(cat image-id.txt)" histories-b.py
python3 acceptance.py >acceptance.log
python3 render-b.py
python3 package-results.py
sha256sum -c archive.sha256
