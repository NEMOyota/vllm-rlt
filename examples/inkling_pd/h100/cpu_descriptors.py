"""Replay the Mini VarLoop HMA plan on CPU with vLLM's pinned NIXL descriptor recorder."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def audit(snapshot, config, plan):
    """Regenerate the H100-sized plan on meta and compare the observed CUDA view metadata."""
    import torch
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    native = get_kv_cache_config_from_groups(config, plan.kv_cache_groups, snapshot["num_blocks"])
    views = allocate_kv_cache(native, torch.device("meta"), KVCacheLayout[snapshot["layout"]])
    rows = snapshot["layers"]
    assert len(views) == len(rows) == len({row["layer"] for row in rows}) == 96
    assert len({row["storage_ptr"] for row in rows}) == 1
    for row in rows:
        name = row["layer"]
        v = views[name]
        group_id = native.transfer_group_index_by_layer[name]
        group = native.transfer_groups[group_id]
        spec = group.kv_cache_specs[name]
        offset = v.storage_offset() * v.element_size()
        page = spec.page_size_bytes
        pitch = v.stride(0) * v.element_size()
        end = offset + (v.shape[0] - 1) * pitch + page
        fields = dict(
            group_id=group_id,
            shape=list(v.shape),
            stride_elements=list(v.stride()),
            dtype=str(v.dtype),
            device="cuda:0",
            storage_offset_bytes=offset,
            storage_nbytes=v.untyped_storage().nbytes(),
            physical_axis0_pitch_bytes=pitch,
            block_size_tokens=group.block_size,
            spec_page_size_bytes=page,
            group_page_size_bytes=group.page_size_bytes,
            spec_repr=repr(spec),
        )
        for key, expected in fields.items():
            assert row[key] == expected, (name, key, row[key], expected)
        assert int(row["data_ptr"], 16) - int(row["storage_ptr"], 16) == offset, name
        assert end <= row["storage_nbytes"], name
    print(
        json.dumps(
            dict(
                historical_views=len(rows),
                groups=len(native.transfer_groups),
                unique_starts=len({r["data_ptr"] for r in rows}),
                backing_bytes=rows[0]["storage_nbytes"],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_source", type=Path)
    parser.add_argument("model_config", type=Path, help="Mini VarLoop checkpoint config.json")
    parser.add_argument("--geometry", type=Path, help="optional historical TP1 H100 snapshot")
    args = parser.parse_args()
    sys.path.insert(0, str(args.vllm_source.resolve()))
    import torch
    from tests.v1.kv_connector.unit import test_nixl_desc_geometry as geo
    from transformers import OPTConfig
    from vllm.platforms import current_platform
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_rlt.worker.pd import validate_inkling_pages

    text = SimpleNamespace(**json.loads(args.model_config.read_text())["text_config"])
    text.loop_core_layers = range(text.loop_config["core_start"], text.loop_config["core_end"])
    snapshot = json.loads(args.geometry.read_text()) if args.geometry else None
    planner = kv_cache_planning.get_kv_cache_configs
    grouping = kv_cache_planning.get_global_kv_cache_groups
    worker = geo._real_model_worker

    def groups(config, *args, **kwargs):
        config.model_config.max_model_len = 4608
        return grouping(config, *args, **kwargs)

    def allocate(config, *args, **kwargs):
        # The group plan is already resolved at the production context limit.
        # The recording transfer uses two live pages per group.
        config.model_config.max_model_len = 64
        config.cache_config.num_gpu_blocks_override = 128
        return planner(config, *args, **kwargs)

    def checked_worker(engine, config, plan, caches):
        validate_inkling_pages(text, plan, caches, torch.device("cpu"))
        if snapshot and engine == "P" and tp == 1 and layout == snapshot["layout"]:
            audit(snapshot, config, plan)
        native = worker(engine, config, plan, caches)
        print(
            json.dumps(
                dict(
                    engine=engine,
                    groups=len(plan.transfer_groups),
                    views=len(caches),
                    regions=native.num_regions,
                    group_regions=native._group_region_indices,
                )
            ),
            flush=True,
        )
        return native

    def conv_factory(heads, head_dim):
        # InklingConvState(replicate_hidden=True) packs K, V and two full-hidden streams.
        packed = 2 * head_dim + 2 * (text.hidden_size // heads)

        def conv(size, pad):
            spec = AttentionSpec(
                block_size=text.sconv_kernel_size,
                num_kv_heads=heads,
                head_size=1 << (packed - 1).bit_length(),
                head_size_v=0,
                dtype=torch.bfloat16,
            )
            return SlidingWindowManager.layer_config(spec, sliding_window=text.sconv_kernel_size)

        return conv

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        OPTConfig().save_pretrained(folder)
        factory = geo.create_vllm_config

        def config(**kwargs):
            value = factory(model=folder, **kwargs)
            value.scheduler_config.disable_hybrid_kv_cache_manager = False
            return value

        with (
            patch.object(geo, "create_vllm_config", config),
            patch.object(geo, "_real_model_worker", checked_worker),
            patch.object(current_platform, "device_type", "cpu"),
            patch.object(kv_cache_planning, "get_global_kv_cache_groups", groups),
            patch.object(kv_cache_planning, "get_kv_cache_configs", allocate),
        ):
            for tp in (1, 2):
                layers = []
                for layer in range(text.num_hidden_layers):
                    local = layer in text.local_layer_ids
                    heads = (
                        text.swa_num_key_value_heads if local else text.num_key_value_heads
                    ) // tp
                    dim = text.swa_head_dim if local else text.head_dim
                    passes = [".pass1", ".pass2"] if layer in text.loop_core_layers else []
                    prefix = f"model.layers.{layer}."
                    for suffix in ["", *passes]:
                        layers.append((prefix + "conv_state" + suffix, conv_factory(heads, dim)))
                    for suffix in [*passes, ""]:
                        attn = geo._attn(
                            heads, dim, window=text.sliding_window_size if local else None
                        )
                        layers.append((prefix + "attn" + suffix, attn))
                with patch.dict(geo._REAL_MODELS, {"Inkling": (64, layers)}):
                    for layout in ("LBNHC", "LBHNC"):
                        geo.test_real_model_layout_pull_copies_every_page("Inkling", layout, layout)
                        print(
                            json.dumps(
                                dict(
                                    layout=layout,
                                    logical_tp=tp,
                                    views=96,
                                    result="PASS",
                                    transport="recorded CPU copies",
                                )
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
