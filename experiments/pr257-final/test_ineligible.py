"""Unvalidated runtime combinations must decline before any startup vote or graph launch."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("owner", "field", "value"),
    [
        ("cfg", "speculative_config", object()),
        ("cfg", "kv_transfer_config", object()),
        ("cfg", "lora_config", object()),
        ("parallel", "tensor_parallel_size", 1),
        ("parallel", "distributed_executor_backend", "ray"),
        ("parallel", "prefill_context_parallel_size", 2),
        ("parallel", "decode_context_parallel_size", 2),
        ("parallel", "data_parallel_size", 2),
        ("parallel", "enable_expert_parallel", True),
    ],
)
def test_decline_before_inventory(owner, field, value, monkeypatch):
    import torch

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager

    parallel = SimpleNamespace(
        tensor_parallel_size=2,
        world_size=2,
        nnodes=1,
        distributed_executor_backend="mp",
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
        use_ubatching=False,
    )
    config = SimpleNamespace(
        parallel_config=parallel, speculative_config=None, kv_transfer_config=None, lora_config=None
    )
    setattr(config if owner == "cfg" else parallel, field, value)
    manager = object.__new__(LoopCudaGraphManager)
    manager.config = config

    def unexpected_vote(*args, **kwargs):
        pytest.fail("ineligible configuration reached rank negotiation")

    monkeypatch.setattr(torch.distributed, "all_gather_object", unexpected_vote)
    assert manager._enable_tp_decode_padding(None, None) is False
