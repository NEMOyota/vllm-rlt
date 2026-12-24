#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export VLLM_PLUGINS="" VLLM_TARGET_DEVICE=cpu PYTHONDONTWRITEBYTECODE=1
python -c 'from vllm.v1.engine.core import EngineCore; print("EngineCore import PASS")'
python -m pytest -q -rs -p no:cacheprovider --tb=short \
  tests/plugin/test_{core_continuation,ordinary_inputs,mp_loop_step,executor_selection,span_serialization}.py \
  tests/plugin/test_{cuda_graph_execution,cuda_graph_metadata,arloop,ouro_packed_decode}.py \
  tests/plugin/test_{engine_contract,runtime_args,ascend_adaptation}.py
