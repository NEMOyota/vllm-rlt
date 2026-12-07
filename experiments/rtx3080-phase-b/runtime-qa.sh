#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p qa
tar xzf /home/nemo/experiments/rlt-tp-padding.Mo1Jfk/qa-tools.tgz -C qa
tar xzf plugin.tgz -C qa tests
im=$(cat image-id.txt)
docker run --rm --gpus device=0 --network none --entrypoint python -e CUDA_VISIBLE_DEVICES='' -e HF_HUB_OFFLINE=1 -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -e PYTHONPATH=/qa -v "$PWD/qa:/qa:ro" -w /qa "$im" -m pytest -q -p no:cacheprovider tests/plugin/test_runtime_config.py tests/plugin/test_cuda_graph_execution.py tests/plugin/test_cuda_graph_metadata.py tests/plugin/test_scheduler_stages.py >runtime-qa.log 2>&1
