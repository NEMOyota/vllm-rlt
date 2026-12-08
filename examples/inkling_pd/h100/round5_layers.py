"""Observe real layer inputs and outputs at the target token on an eager TP1 worker."""

from pathlib import Path

import torch
from round5_tensor import metrics
from safetensors.torch import load_file, save_file


def target_rows(order, offsets, positions):
    """Join the scheduled request to its actual token row, including packed prefill."""
    result = []
    for i, request in enumerate(order):
        if request not in (1, 4):
            continue
        for row in range(offsets[i], offsets[i + 1]):
            pos = positions[row]
            if pos in (127, 143 if request == 1 else 132):
                result.append((request, pos, row))
    return result


def trace_layer(call, folder, targets, layer, depth, stack, blocks, inputs, bank, *args, **kwargs):
    if not targets:
        return call(layer, depth, stack, blocks, inputs, bank, *args, **kwargs)

    def copy_row(tensor, row):
        if tensor.ndim != 3 or not 0 <= row < tensor.shape[1]:
            raise ValueError("unexpected layer tensor or physical token row")
        return tensor[:, row, :].detach().to(device="cpu", copy=True).contiguous()

    before = {}
    for req, pos, row in targets:
        tensors = {"in.stack": copy_row(stack[: blocks + 1], row)}
        for name, value in (("in.inputs", inputs), ("in.bank", bank)):
            if value is not None:
                tensors[name] = copy_row(value, row)
        before[req, pos, row] = tensors
    count, output = call(layer, depth, stack, blocks, inputs, bank, *args, **kwargs)
    for (req, pos, row), tensors in before.items():
        tensors["out.stack"] = copy_row(stack[: count + 1], row)
        tensors["out.inputs"] = copy_row(output, row)
        dest = folder / f"layers-{req}-{pos}"
        dest.mkdir(exist_ok=True, parents=True)
        file = dest / f"layer-{layer}-pass-{depth}.safetensors"
        # Multiple visits to the same logical point would make the trace ambiguous.
        with file.open("xb"):
            pass
        save_file(tensors, str(file))
    return count, output


def first_boundary(left: Path, right: Path):
    visits = (
        [(i, 0) for i in range(6)]
        + [(i, p) for p in range(3) for i in range(6, 18)]
        + [(i, 0) for i in range(18, 24)]
    )
    files = [f"layer-{i}-pass-{p}.safetensors" for i, p in visits]
    for root in (left, right):
        if {p.name for p in root.glob("*.safetensors")} != set(files):
            raise ValueError(f"incomplete layer/pass trace in {root}")
    last_equal = None
    for (layer, depth), file in zip(visits, files, strict=True):
        a, b = (load_file(str(root / file)) for root in (left, right))
        if set(a) != set(b):
            return dict(
                status="DIFFERENT_LAYER_INPUT_LAYOUT",
                layer=layer,
                depth=depth,
                keys=[sorted(a), sorted(b)],
                last_equal=last_equal,
            )
        for key in ("in.stack", "in.inputs", "in.bank", "out.stack", "out.inputs"):
            if key not in a:
                continue
            x, y = a[key], b[key]
            point = dict(layer=layer, depth=depth, tensor=key)
            if x.shape != y.shape or x.dtype != y.dtype:
                return dict(
                    status="DIFFERENT_LAYER_INPUT_LAYOUT", point=point, last_equal=last_equal
                )

            def raw(t):
                return (t.view(torch.uint16) if t.dtype == torch.bfloat16 else t).numpy()

            result = metrics(raw(x), raw(y), str(x.dtype).removeprefix("torch."))
            if result["differing"]:
                return dict(
                    status="FIRST_OBSERVED_LAYER_DIFFERENCE",
                    point=point,
                    last_equal=last_equal,
                    metrics=result,
                    source_files=[str(left / file), str(right / file)],
                )
            last_equal = point
    return dict(status="OBSERVED_LAYER_ROWS_EQUAL", visits=len(files))
