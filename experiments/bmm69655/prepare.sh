#!/usr/bin/env bash
# Stage a fresh experiment from the archived RTX host tooling.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?fresh directory}
old=${2:-/home/nemo/experiments/remaining.dmiFu3}
mkdir "$root"
cp "$here"/*.py "$here"/*.sh "$here/controller.patch" "$root/"
cd "$root"
mkdir out
cp -a "$old/tools" .
for x in cache kernel-cache src;do ln -s "$old/$x" "$x";done
docker run --rm --entrypoint cat inkling-plugin:phase-b-53dstg /opt/inkling-venv/lib/python3.12/site-packages/vllm/models/inkling2/nvidia/loop.py >loop.py
patch -p1 <controller.patch
cp bi69655.py tools/
python3 setup_cases.py "$PWD"
