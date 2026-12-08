"""Read the same logical Inkling state on native and RLT TP1 workers."""

import json
from time import monotonic_ns

import torch
from safetensors.torch import save_file
from state_contract import stream_mask


def gather_state(runner, row, frontier, *, native_descriptors=True):
    states, layout = {}, {}
    groups = runner.kv_cache_config.kv_cache_groups
    if native_descriptors:
        worker = runner._inkling_transfer.kv_connector.connector_worker
        addresses = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]
        starts = [sum(worker.region_num_blocks[:r]) for r in range(len(addresses))]
    for group_id, (group, mapping) in enumerate(zip(groups, row["groups"], strict=True)):
        width = group.block_size
        first = max(0, frontier - group.sliding_window_reach) if group.sliding_window_reach else 0
        positions = torch.arange(first, frontier, device=runner.device)
        pages = mapping["blocks"][first // width : (frontier - 1) // width + 1]
        if len(pages) != (frontier - 1) // width - first // width + 1 or len(set(pages)) != len(
            pages
        ):
            raise ValueError("short or aliased live block range")
        ids = torch.tensor(mapping["blocks"], device=runner.device)[positions // width]
        if not ids.numel() or int(ids.min()) <= 0:
            raise ValueError("missing live logical page")
        for name in group.layer_names:
            view = runner.kv_caches_by_layer[name]
            if (
                name in states
                or view.ndim != 4
                or view.shape[2] != width
                or int(ids.max()) >= view.shape[0]
            ):
                raise ValueError("invalid owner or physical cache shape")
            states[name] = view.transpose(1, 2)[ids, positions % width].detach().cpu().contiguous()
            ranges = None
            if ".conv_state" in name:
                owner = runner.vllm_config.compilation_config.static_forward_context[name]
                if owner.prefix != name or owner.kv_cache.data_ptr() != view.data_ptr():
                    raise ValueError("wrong Short Conv owner")
                ranges = owner.stream_ranges
                stream_mask(view.shape[-1], ranges, view.device)
            spec = group.kv_cache_specs[name]
            descriptors = None
            if native_descriptors:
                transfer_id = runner.kv_cache_config.transfer_group_index_by_layer[name]
                (region,) = [
                    r
                    for r in worker._group_region_indices[transfer_id]
                    if addresses[r] == view.data_ptr()
                    and worker.block_len_per_layer[r] == spec.page_size_bytes
                    and worker.block_stride_per_layer[r] == view.stride(0) * view.element_size()
                ]
                if any(b >= worker.region_num_blocks[region] for b in pages):
                    raise ValueError("page outside registered native region")
                descriptors = [starts[region] + b for b in pages]
            layout[name] = dict(
                group=group_id,
                page_bytes=spec.page_size_bytes,
                block_stride_bytes=view.stride(0) * view.element_size(),
                descriptors=descriptors,
                region_start=starts[region] if native_descriptors else None,
                region_blocks=worker.region_num_blocks[region] if native_descriptors else None,
                transfer_group=transfer_id if native_descriptors else None,
                first=first,
                end=frontier,
                ranges=ranges,
                block_size=width,
                physical_pages=pages,
            )
    return states, layout


def snapshot(runner, row, frontier, base, role, descriptors):
    states, layout = gather_state(runner, row, frontier, native_descriptors=descriptors)
    expected = {
        f"model.layers.{i}.{kind}" + (f".pass{p}" if p else "")
        for i in range(24)
        for p in range(3 if 6 <= i < 18 else 1)
        for kind in ("attn", "conv_state")
    }
    if set(states) != expected:
        raise ValueError("incomplete 96-owner Inkling state")
    base.mkdir()
    save_file(states, str(base / "state.safetensors"))
    (base / "map.json").write_text(
        json.dumps(dict(role=role, row=row, layout=layout, ns=monotonic_ns()))
    )
