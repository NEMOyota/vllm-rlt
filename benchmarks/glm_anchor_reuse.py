"""Time GLM Core state save/restore on one CPU or NPU. No weights or vLLM engine."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.models.glm_loop.state import restore_stage, save_stage
from vllm_rlt.worker.loop_execution import LoopExecution, PreparedBatch


@torch.inference_mode()
def measure(device: str, rows: int, width: int, iterations: int, groups: int = 7) -> dict:
    if min(rows, width, iterations, groups) <= 0:
        raise ValueError("Expected positive rows, width, iterations and groups")
    if device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
        sync = torch.npu.synchronize
    else:

        def sync():
            pass

    spans = tuple(LoopSpan(str(i), i, 1, 0) for i in range(rows))
    keys = tuple((s.request_id, i, i, 1, False) for i, s in enumerate(spans))
    store = {}
    writer = LoopExecution(LoopOp.CORE, spans, store, {})
    writer.ordered_spans = spans
    next_spans = tuple(replace(s, depth=1) for s in spans)
    reader = LoopExecution(LoopOp.CORE, next_spans, store, {})
    reader.ordered_spans = next_spans
    batch = PreparedBatch(keys, SimpleNamespace(), SimpleNamespace())
    anchors = tuple(range(groups))
    base = torch.arange(rows * width, device=device, dtype=torch.int32).reshape(rows, width)
    buffers = {i: base + i for i in anchors}
    hidden = torch.arange(rows, device=device).reshape(1, rows, 1).expand(1, rows, 4096)
    stack = hidden.to(torch.bfloat16).contiguous()

    def bridge(retained: bool, poison: bool = False):
        save_stage(
            writer,
            batch if retained else None,
            stack,
            None,
            buffers,
            anchors,
            source_stage=("core", 0),
            from_graph=True,
            snapshot_anchors=True,
        )
        if poison:
            for tensor in buffers.values():
                tensor.fill_(999999)
        recovered, _ = restore_stage(
            reader,
            batch,
            rows,
            buffers,
            anchors,
            expected_source_stage=("core", 0),
            expect_beta=False,
        )
        return recovered

    timings = {False: [], True: []}
    for retained in timings:
        torch.testing.assert_close(bridge(retained, True), stack, rtol=0, atol=0)
        for i, tensor in buffers.items():
            torch.testing.assert_close(tensor, base + i, rtol=0, atol=0)
        for _ in range(5):
            bridge(retained)
    for order in ((False, True), (True, False), (False, True)):
        for retained in order:
            sync()
            start = perf_counter()
            for _ in range(iterations):
                bridge(retained)
            sync()
            timings[retained].append((perf_counter() - start) * 1e6 / iterations)
    if store or batch.packed_state is not None:
        raise RuntimeError("unconsumed stage state")
    return dict(
        device=device,
        rows=rows,
        width=width,
        groups=groups,
        poison="PASS",
        per_span_us=median(timings[False]),
        retained_us=median(timings[True]),
        snapshot_index_bytes=groups * base.numel() * base.element_size(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 3, 8, 32])
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    for rows in args.rows:
        print(json.dumps(measure(args.device, rows, args.width, args.iterations)), flush=True)


if __name__ == "__main__":
    main()
