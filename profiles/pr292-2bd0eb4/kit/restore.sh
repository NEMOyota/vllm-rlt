#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /opt/pr292
date -u +%s >out/restore-start
bash /workspace/scripts/h100-volume-kit/bootstrap-local.sh --volume /workspace --release inkling-h100-v1 --expect b8847e496c9e2099738f6c037168b024a6bcaeab8ef9b13cd7f02e982155b75d >out/restore.log 2>&1
test -x /opt/rlt-runtime/venv/bin/python
date -u +%s >out/restore-end
