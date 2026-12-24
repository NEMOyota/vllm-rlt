#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
base=$PWD
source /opt/rlt-runtime/scripts/bootstrap.sh
cd "$base"
unset PYTHONPATH PYTHONOPTIMIZE
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
py=/opt/rlt-runtime/venv/bin/python
"$py" -uB kit/driver.py
"$py" -uB kit/analyze.py out
