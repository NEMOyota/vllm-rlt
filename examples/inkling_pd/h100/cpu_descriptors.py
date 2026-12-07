"""Exercise pinned native NIXL READ descriptors with vLLM's recording CPU transport."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_source", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.vllm_source.resolve()))
    import torch
    from tests.v1.kv_connector.unit import test_nixl_desc_geometry as geo
    from transformers import OPTConfig
    from vllm.platforms import current_platform
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    planner = kv_cache_planning.get_kv_cache_configs

    def allocate(config, *args, **kwargs):
        config.cache_config.num_gpu_blocks_override = 64
        return planner(config, *args, **kwargs)

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        OPTConfig().save_pretrained(folder)
        factory = geo.create_vllm_config

        def config(**kwargs):
            value = factory(model=folder, **kwargs)
            # CPU build auto-disables HMA. This exercises the actual GPU HMA
            # plan and descriptor math using CPU storage and a recording agent.
            value.scheduler_config.disable_hybrid_kv_cache_manager = False
            return value

        with (
            patch.object(geo, "create_vllm_config", config),
            patch.object(current_platform, "device_type", "cpu"),
            patch.object(kv_cache_planning, "get_kv_cache_configs", allocate),
        ):
            for tp in (1, 2):
                heads = 8 // tp

                def conv(size, pad):
                    # The manager can enlarge kernel-size pages to align with attention.
                    spec = AttentionSpec(
                        block_size=4,
                        num_kv_heads=heads,
                        head_size=2048,
                        head_size_v=0,
                        dtype=torch.bfloat16,
                    )
                    return SlidingWindowManager.layer_config(spec, sliding_window=4)

                layers = []
                for depth in range(3):
                    layers.extend(
                        [
                            (f"core.{depth}.attn", geo._attn(heads, 128)),
                            (f"core.{depth}.conv_state", conv),
                        ]
                    )
                with patch.dict(geo._REAL_MODELS, {"Inkling": (64, layers)}):
                    for layout in ("LBNHC", "LBHNC"):
                        geo.test_real_model_layout_pull_copies_every_page("Inkling", layout, layout)
                        print(
                            json.dumps(
                                dict(
                                    physical_layout=layout,
                                    shard_heads=heads,
                                    logical_tp=tp,
                                    passes=3,
                                    transport="recorded CPU copies",
                                )
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
