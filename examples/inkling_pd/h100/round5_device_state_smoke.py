"""Single-device BF16 gather sanity check. No model, communication, or NIXL backend."""

import json
from types import SimpleNamespace as NS

import torch
from round5_state import gather_state
from state_contract import compare_state


def check():
    device = torch.device("cuda:0")
    width = 4
    names = ("model.layers.6.attn.pass2", "model.layers.6.conv_state.pass2")
    groups = [
        NS(
            block_size=width,
            sliding_window_reach=window,
            layer_names=[n],
            kv_cache_specs={n: NS(page_size_bytes=width * 8 * 2)},
        )
        for n, window in zip(names, (0, 3), strict=True)
    ]

    def allocated():
        backing = torch.zeros(10, 1, width, 8, dtype=torch.bfloat16, device=device)
        owners = {
            names[1]: NS(
                prefix=names[1], stream_ranges=[(0, 1), (1, 1), (2, 1), (3, 1)], kv_cache=backing
            )
        }
        return NS(
            device=device,
            kv_cache_config=NS(kv_cache_groups=groups),
            kv_caches_by_layer=dict.fromkeys(names, backing),
            vllm_config=NS(compilation_config=NS(static_forward_context=owners)),
        ), backing

    source, x = allocated()
    dest, y = allocated()
    left = [[2, 4], [3, 5]]
    right = [[8, 6], [1, 7]]
    for i, (src, dst) in enumerate(zip(left, right, strict=True)):
        payload = (
            torch.arange(2 * width * 8, device=device).reshape(2, 1, width, 8).to(torch.bfloat16)
            + i * 64
        )
        x[src] = payload
        y[dst] = payload

    def take(runner, pages):
        return gather_state(
            runner, dict(groups=[dict(blocks=b) for b in pages]), 7, native_descriptors=False
        )[0]

    reference = take(source, left)
    got = take(dest, right)
    if not all(
        torch.equal(reference[n].view(torch.int16), got[n].view(torch.int16)) for n in names
    ):
        raise AssertionError("wrong gathered rows")
    y[right[1][1], 0, 1, 7] += 1
    changed = take(dest, right)[names[1]]
    delta = compare_state(
        reference[names[1]], changed, reference[names[1]], [(0, 1), (1, 1), (2, 1), (3, 1)]
    )
    if (delta["ref_p_effective"], delta["ref_p_padding"], delta["p_d_full"]) != (0, 1, 1):
        raise AssertionError("wrong Short Conv semantic mask")
    return dict(
        scope="single-device synthetic state",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        source_pages=left,
        dest_pages=right,
        active_rows=[reference[n].shape[0] for n in names],
        negative_control=delta,
        status="PASS",
    )


if __name__ == "__main__":
    print(json.dumps(check()))
