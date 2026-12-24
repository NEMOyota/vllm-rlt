"""Reject a single incorrect row anywhere, across matching and padded CPU frames."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.plugin.test_core_continuation import bind, make_continuation, publish_frame
from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.core.output import LoopSchedulerOutput
from vllm_rlt.worker.loop_execution import LoopExecution


def sweep(tp, n, width):
    r, _, _ = make_continuation(tp=tp, coordinated=tp > 1, width=width)
    b = r._loop_input_builder.prepared_batch
    g = r._loop_cudagraph_manager
    names = [f"r-{i}" for i in range(n)]
    starts = list(range(7, 7 + n))
    spans = tuple(LoopSpan(name, start, 1, 1) for name, start in zip(names, starts, strict=True))
    r.req_states.req_id_to_index = {k: n - i - 1 for i, k in enumerate(names)}
    r.req_states.num_computed_tokens_np = np.array(starts[::-1], dtype=np.int32)
    b.input_batch.req_ids = names.copy()
    b.input_batch.num_tokens_after_padding = width
    b.row_keys = tuple((k, n - i - 1, starts[i], 1, False) for i, k in enumerate(names))
    b.descriptor = BatchExecutionDescriptor(CUDAGraphMode.FULL, width, width, 1)
    out = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    cached = out.scheduled_cached_reqs
    cached.req_ids = names.copy()
    cached.num_computed_tokens = starts.copy()
    cached.new_block_ids = [None] * n
    publish_frame(r, spans)
    frame = b.replay_frame
    assert frame is not None and frame.width == width
    counts = Counter()

    def run(label, rows, positive=False):
        # Each fault starts from the same immutable, already published views.
        b.replay_frame = frame
        out.spans = rows
        step = LoopExecution(LoopOp.CORE, rows, {}, {}, g)
        hit = bind(r, out, step)
        assert hit == positive, (tp, n, label, rows)
        if not hit:
            assert step.prepared_batch is None and b.replay_frame is None
        else:
            assert step.num_tokens_after_padding == (width if width > n else None)
        counts[label] += 1

    run("valid", spans, True)
    run("valid_last_core", tuple(replace(row, last_core=True) for row in spans), True)
    for i, name in enumerate(names):
        for attr, value in {
            "request_id": "different",
            "token_start": 42 + n,
            "token_count": 2,
            "sample": True,
            "last_core": True,
            "exit_threshold": 0.25,
            "propose_draft": True,
            "input_token": 0,
            "block_start": 0,
            "draft_coda": True,
            "prefill": True,
            "depth": 0,
        }.items():
            rows = spans[:i] + (replace(spans[i], **{attr: value}),) + spans[i + 1 :]
            run(attr, rows)
        slot = r.req_states.req_id_to_index.pop(name)
        run("missing_owner", spans)
        r.req_states.req_id_to_index[name] = (slot + 1) % n
        run("reassigned_slot", spans)
        r.req_states.req_id_to_index[name] = slot
        r.req_states.num_computed_tokens_np[slot] += 1
        run("stale_position", spans)
        r.req_states.num_computed_tokens_np[slot] -= 1
        out.num_scheduled_tokens[name] = 2
        run("row_count", spans)
        out.num_scheduled_tokens[name] = 1
        cached.num_computed_tokens[i] += 1
        run("start", spans)
        cached.num_computed_tokens[i] -= 1
        swapped = names.copy()
        j = (i + 1) % n
        swapped[i], swapped[j] = swapped[j], swapped[i]
        out.num_scheduled_tokens = dict.fromkeys(swapped, 1)
        run("order", spans)
        out.num_scheduled_tokens = dict.fromkeys(names, 1)
    print(
        json.dumps(
            dict(
                tp=tp, n=n, width=width, valid=2, rejected=sum(counts.values()) - 2, by_fault=counts
            )
        ),
        flush=True,
    )


for tp in (1, 2, 4):
    for n, w in ((2, 2), (7, 8), (31, 32), (128, 128)):
        sweep(tp, n, w)
