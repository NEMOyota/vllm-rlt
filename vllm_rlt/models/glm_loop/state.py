"""Per-span and batch-resident cross-stage state for GLM-5.4 in vLLM-RLT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from vllm_rlt.core.loop_types import LoopOp, LoopSpan
from vllm_rlt.worker.loop_execution import InputRowKey, LoopExecution, LoopStateStore, PreparedBatch


@dataclass(slots=True)
class GlmLoopSpanState:
    """State carried across a stage boundary for one `(request_id, token_start)` span.

    - `PRELUDE -> CORE[0]`: `hidden = x_0`, `beta = beta_0`, `topk` (empty on GLM-5.4).
    - `CORE[k] -> CORE[k+1]`: `hidden = x_{k+1}`, `beta = beta_{k+1}`, `topk = cycle-0 anchors`.
    - `CORE[K-1] -> CODA`: `hidden = x_K`, `beta = None`, `topk = coda anchors` (empty on GLM-5.4).
    """

    hidden: torch.Tensor
    beta: torch.Tensor | None = None
    topk: dict[int, torch.Tensor] | None = None
    # Ascend computes beta in the gate. Hidden-only boundaries need an explicit
    # producer to distinguish Prelude from the last Core after rebatching.
    source_stage: tuple[str, int] | None = None


def fill_empty_topk(buf: torch.Tensor, start_row: int, end_row: int) -> None:
    """Fill padded Top-K rows with token 0 alone, matching upstream `empty_topk`.

    Keeping column 0 at 0 and columns 1..K-1 at -1 guarantees packed-union
    kernels always see one valid index per row while never reading stale data.
    """
    if start_row >= end_row:
        return
    tail = buf[start_row:end_row]
    tail.fill_(-1)
    tail[:, 0] = 0


def _snapshot_topk(
    buffers: Mapping[int, torch.Tensor], anchors: Sequence[int], live_rows: int
) -> dict[int, torch.Tensor]:
    return {anchor: buffers[anchor][:live_rows].clone() for anchor in anchors}


def store_stage_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    hidden: torch.Tensor,
    beta: torch.Tensor | None,
    anchor_buffers: Mapping[int, torch.Tensor],
    anchor_ids: Sequence[int],
    *,
    clone: bool,
    source_stage: tuple[str, int] | None = None,
) -> None:
    """Slice and persist per-span stage states into `states_by_request`."""
    if not spans:
        return

    live_rows = sum(span.token_count for span in spans)
    single_exact = len(spans) == 1 and not clone and hidden.shape[0] == live_rows
    if not single_exact:
        hidden = hidden[:live_rows].clone()
    if beta is not None and not (single_exact and beta.shape[0] == live_rows):
        beta = beta[:live_rows].clone()
    _publish_rows(
        states_by_request,
        spans,
        hidden,
        beta,
        _snapshot_topk(anchor_buffers, anchor_ids, live_rows),
        source_stage,
    )


def _publish_rows(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    hidden: torch.Tensor,
    beta: torch.Tensor | None,
    topk: Mapping[int, torch.Tensor],
    source_stage: tuple[str, int] | None,
) -> None:
    """Publish views of already owned rows, never views of live SFA or graph buffers."""
    if len(spans) == 1:
        span = spans[0]
        states_by_request.setdefault(span.request_id, {})[span.token_start] = GlmLoopSpanState(
            hidden=hidden, beta=beta, topk=dict(topk) if topk else None, source_stage=source_stage
        )
        return

    lengths = [span.token_count for span in spans]
    hidden_parts = hidden.split(lengths, dim=0)
    beta_parts = beta.split(lengths, dim=0) if beta is not None else None
    topk_by_anchor = {anchor: rows.split(lengths, dim=0) for anchor, rows in topk.items()}
    for idx, span in enumerate(spans):
        part_topk = (
            {anchor: parts[idx] for anchor, parts in topk_by_anchor.items()}
            if topk_by_anchor
            else None
        )
        states_by_request.setdefault(span.request_id, {})[span.token_start] = GlmLoopSpanState(
            hidden=hidden_parts[idx],
            source_stage=source_stage,
            beta=None if beta_parts is None else beta_parts[idx],
            topk=part_topk,
        )


def pop_and_pack_stage_states(
    states_by_request: LoopStateStore,
    spans: tuple[LoopSpan, ...],
    total_rows: int,
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: Sequence[int],
    *,
    expect_beta: bool,
    expected_source_stage: tuple[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pop per-span states in `spans` order, pack hidden/beta, and restore Top-K buffers."""
    if not spans:
        raise ValueError("GLM-5.4 stage restore requires at least one span")

    saved_states: list[GlmLoopSpanState] = []
    for span in spans:
        req_states = states_by_request.get(span.request_id)
        if req_states is None or span.token_start not in req_states:
            raise KeyError(
                f"Missing GLM-5.4 stage state for request={span.request_id!r} "
                f"token_start={span.token_start}"
            )
        state = req_states[span.token_start]
        if not isinstance(state, GlmLoopSpanState):
            raise TypeError(f"Expected GlmLoopSpanState, got {type(state).__name__}")
        if expected_source_stage is not None and state.source_stage != expected_source_stage:
            raise ValueError(
                f"GLM-5.4 expected state from {expected_source_stage}, got {state.source_stage}"
            )
        if state.hidden.shape[0] != span.token_count:
            raise ValueError(
                f"GLM-5.4 stage state row mismatch for request={span.request_id!r} "
                f"token_start={span.token_start}: expected {span.token_count}, "
                f"got {state.hidden.shape[0]}"
            )
        saved_states.append(state)

    live_rows = sum(span.token_count for span in spans)
    if live_rows > total_rows:
        raise ValueError(
            f"GLM-5.4 live token rows ({live_rows}) exceed target batch rows ({total_rows})"
        )

    first = saved_states[0]
    if len(saved_states) == 1 and live_rows == total_rows:
        hidden = first.hidden
    else:
        hidden = first.hidden.new_empty((total_rows, *first.hidden.shape[1:]))
        if len(saved_states) == 1:
            hidden[:live_rows].copy_(first.hidden)
        else:
            torch.cat([s.hidden for s in saved_states], dim=0, out=hidden[:live_rows])
        if live_rows < total_rows:
            hidden[live_rows:].zero_()

    beta: torch.Tensor | None = None
    if expect_beta:
        beta_parts: list[torch.Tensor] = []
        for span, s in zip(spans, saved_states, strict=True):
            if s.beta is None:
                raise ValueError(
                    f"Missing GLM-5.4 beta damp gate state for request={span.request_id!r} "
                    f"token_start={span.token_start}"
                )
            if s.beta.shape[0] != span.token_count:
                raise ValueError(
                    f"GLM-5.4 beta row mismatch for request={span.request_id!r}: "
                    f"expected {span.token_count}, got {s.beta.shape[0]}"
                )
            beta_parts.append(s.beta)
        if len(beta_parts) == 1 and live_rows == total_rows:
            beta = beta_parts[0]
        else:
            beta = beta_parts[0].new_empty((total_rows, *beta_parts[0].shape[1:]))
            if len(beta_parts) == 1:
                beta[:live_rows].copy_(beta_parts[0])
            else:
                torch.cat(beta_parts, dim=0, out=beta[:live_rows])
            if live_rows < total_rows:
                beta[live_rows:].zero_()

    if restore_anchor_ids:
        _restore_topk(
            anchor_buffers,
            restore_anchor_ids,
            total_rows,
            live_rows,
            [(span, state.topk) for span, state in zip(spans, saved_states, strict=True)],
        )

    # Consume only after validating and packing the entire batch.
    for span in spans:
        req_states = states_by_request[span.request_id]
        del req_states[span.token_start]
        if not req_states:
            del states_by_request[span.request_id]
    return hidden, beta


def _source_label(span: LoopSpan | None) -> str:
    if span is None:
        return "retained batch"
    return f"request={span.request_id!r} token_start={span.token_start}"


def _restore_topk(
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: Sequence[int],
    total_rows: int,
    live_rows: int,
    sources: Sequence[tuple[LoopSpan | None, Mapping[int, torch.Tensor] | None]],
) -> None:
    """Validate and restore per-span views or one packed snapshot (span=None)."""
    # A malformed later anchor must not overwrite earlier live or padded rows.
    # Retain only references to the saved slices until all anchors validate.
    topk_writes: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    for anchor in restore_anchor_ids:
        buf = anchor_buffers[anchor]
        if buf.shape[0] < total_rows:
            raise ValueError(
                f"GLM-5.4 Top-K buffer for anchor {anchor} has {buf.shape[0]} rows, "
                f"need at least {total_rows}"
            )
        row_shape = buf.shape[1:]
        dtype, device = buf.dtype, buf.device
        topk_parts: list[torch.Tensor] = []
        for span, source in sources:
            if source is None or anchor not in source:
                raise KeyError(f"Missing saved Top-K for anchor {anchor} on {_source_label(span)}")
            topk_part = source[anchor]
            rows = live_rows if span is None else span.token_count
            if topk_part.shape != (rows, *row_shape):
                raise ValueError(
                    f"GLM-5.4 Top-K shape mismatch for anchor {anchor} on {_source_label(span)}: "
                    f"expected {(rows, *row_shape)}, got {tuple(topk_part.shape)}"
                )
            if topk_part.dtype != dtype or topk_part.device != device:
                raise ValueError(
                    f"GLM-5.4 Top-K type or device mismatch for anchor {anchor} on "
                    f"{_source_label(span)}: expected {dtype} on {device}, "
                    f"got {topk_part.dtype} on {topk_part.device}"
                )
            topk_parts.append(topk_part)
        topk_writes.append((buf, topk_parts))

    for buf, topk_parts in topk_writes:
        if len(topk_parts) == 1:
            buf[:live_rows].copy_(topk_parts[0])
        else:
            torch.cat(topk_parts, dim=0, out=buf[:live_rows])
        if live_rows < total_rows:
            fill_empty_topk(buf, live_rows, total_rows)


@dataclass(slots=True)
class GlmLoopBatchState:
    """Retained stage state with stack shape (1, total_rows, hidden).

    By default buffers are borrowed until the next batch. Backends with mutable
    indices can instead own a packed snapshot. Its rows only need splitting if
    the batch changes before the consumer runs.
    """

    stack: torch.Tensor
    beta: torch.Tensor | None
    spans: tuple[LoopSpan, ...]
    states_by_request: LoopStateStore
    anchor_buffers: Mapping[int, torch.Tensor]
    anchor_ids: tuple[int, ...]
    source_stage: tuple[str, int] = ("", -1)
    from_graph: bool = False
    # Only owned snapshots carry their originating physical row layout.
    snapshot_keys: tuple[InputRowKey, ...] | None = None
    borrowed_hidden: bool = False

    @property
    def hidden(self) -> torch.Tensor:
        return self.stack[0]

    def matches_spans(self, spans: tuple[LoopSpan, ...]) -> bool:
        return len(self.spans) == len(spans) and all(
            (a.request_id, a.token_start, a.token_count, a.prefill)
            == (b.request_id, b.token_start, b.token_count, b.prefill)
            for a, b in zip(self.spans, spans, strict=True)
        )

    def unpack(self) -> None:
        if self.snapshot_keys is not None:
            live_rows = sum(span.token_count for span in self.spans)
            # The runner clears the prepared batch before another forward can
            # reuse this graph. Evict a borrowed output before publishing views.
            hidden = self.hidden[:live_rows]
            _publish_rows(
                self.states_by_request,
                self.spans,
                hidden.clone() if self.borrowed_hidden else hidden,
                self.beta[:live_rows] if self.beta is not None else None,
                self.anchor_buffers,
                self.source_stage,
            )
            return
        store_stage_states(
            self.states_by_request,
            self.spans,
            self.stack[0],
            self.beta,
            self.anchor_buffers,
            self.anchor_ids,
            clone=self.from_graph or bool(self.anchor_ids),
            source_stage=self.source_stage,
        )


def prepared_for_stage(step: LoopExecution) -> PreparedBatch | None:
    """Evacuate retained state before reusing its buffers or changing retention."""
    prepared = step.prepared_batch
    if prepared is None:
        return None
    if step.op is LoopOp.PRELUDE or not prepared.keep_model_state:
        prepared.unpack_state()
    return prepared if prepared.keep_model_state else None


def save_stage(
    step: LoopExecution,
    prepared: PreparedBatch | None,
    stack: torch.Tensor,
    beta: torch.Tensor | None,
    anchor_buffers: Mapping[int, torch.Tensor],
    anchor_ids: tuple[int, ...],
    *,
    source_stage: tuple[str, int],
    from_graph: bool = False,
    snapshot_anchors: bool = False,
    link_graph_output: bool = False,
) -> None:
    """Retain the batch when possible, otherwise publish isolated per-span rows."""
    own_rows = snapshot_anchors and bool(anchor_ids)
    if prepared is None or (own_rows and not prepared.row_keys):
        store_stage_states(
            step.states_by_request,
            step.ordered_spans,
            stack[0],
            beta,
            anchor_buffers,
            anchor_ids,
            clone=from_graph or bool(anchor_ids),
            source_stage=source_stage,
        )
        return

    borrow = own_rows and from_graph and link_graph_output
    if own_rows:
        # SFA indices are volatile even when the graph owns its hidden output.
        live_rows = sum(span.token_count for span in step.ordered_spans)
        if not borrow:
            stack = stack.clone()
        if beta is not None:
            beta = beta.clone()
        anchor_buffers = _snapshot_topk(anchor_buffers, anchor_ids, live_rows)
    prepared.packed_state = GlmLoopBatchState(
        stack=stack,
        beta=beta,
        spans=step.ordered_spans,
        states_by_request=step.states_by_request,
        anchor_buffers=anchor_buffers,
        anchor_ids=anchor_ids,
        source_stage=source_stage,
        from_graph=from_graph,
        snapshot_keys=prepared.row_keys if own_rows else None,
        borrowed_hidden=borrow,
    )


def restore_stage(
    step: LoopExecution,
    prepared: PreparedBatch | None,
    total_rows: int,
    anchor_buffers: Mapping[int, torch.Tensor],
    restore_anchor_ids: tuple[int, ...],
    *,
    expected_source_stage: tuple[str, int],
    expect_beta: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(stack, beta)` with `stack` shaped `(1, total_rows, hidden)`."""
    live_rows = sum(span.token_count for span in step.ordered_spans)
    pending = prepared.packed_state if prepared is not None else None
    if pending is not None:
        if not isinstance(pending, GlmLoopBatchState):
            raise TypeError(f"Expected GlmLoopBatchState, got {type(pending).__name__}")
        assert prepared is not None
        if (
            pending.states_by_request is step.states_by_request
            and pending.matches_spans(step.ordered_spans)
            and (pending.snapshot_keys is None or pending.snapshot_keys == prepared.row_keys)
            and pending.source_stage == expected_source_stage
            and pending.stack.shape[1] == total_rows
            and (
                not expect_beta
                or (pending.beta is not None and pending.beta.shape[0] == total_rows)
            )
            and all(anchor in pending.anchor_ids for anchor in restore_anchor_ids)
        ):
            if pending.snapshot_keys is not None:
                _restore_topk(
                    anchor_buffers,
                    restore_anchor_ids,
                    total_rows,
                    live_rows,
                    [(None, pending.anchor_buffers)],
                )
                if live_rows < total_rows:
                    pending.hidden[live_rows:].zero_()
                    if pending.beta is not None:
                        pending.beta[live_rows:].zero_()
            elif live_rows < total_rows:
                for anchor in restore_anchor_ids:
                    fill_empty_topk(anchor_buffers[anchor], live_rows, total_rows)
            prepared.packed_state = None
            return pending.stack, pending.beta
        prepared.unpack_state()

    hidden, beta = pop_and_pack_stage_states(
        step.states_by_request,
        step.ordered_spans,
        total_rows,
        anchor_buffers,
        restore_anchor_ids,
        expect_beta=expect_beta,
        expected_source_stage=expected_source_stage,
    )
    return hidden.unsqueeze(0), beta
