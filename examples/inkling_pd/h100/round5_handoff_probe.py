"""Opt-in Round 5 RLT worker hook. Read actual kernel inputs and handoff cache views."""

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

import numpy as np
from round5_native_probe import layout
from round5_state import snapshot
from witness import Observer


def tag(rid):
    match = re.search(r"qualhist([0-7])end", rid)
    if not match:
        raise ValueError(f"untagged request in isolated wave: {rid}")
    return int(match[1])


def capture_geometry(batch, tables, slots, spans, groups):
    ids = list(batch.req_ids)
    n, padded = int(batch.num_tokens), int(batch.num_tokens_after_padding)
    offsets = list(map(int, batch.query_start_loc_np[: len(ids) + 1]))
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(set(map(tag, ids))) != len(ids)
        or set(ids) != set(spans)
        or not 0 < n <= padded
        or offsets[0] != 0
        or offsets[-1] != n
        or len(tables) != len(groups)
        or tuple(slots.shape) != (len(groups), padded)
    ):
        raise ValueError("incomplete physical batch")
    positions = batch.positions[:n].tolist()
    logits = batch.logits_indices.tolist()
    if any(i < 0 or i >= n for i in logits):
        raise ValueError("invalid logits row")
    rows = []
    for i, rid in enumerate(ids):
        span = spans[rid]
        lo, hi = offsets[i : i + 2]
        if hi <= lo or positions[lo:hi] != list(range(span.token_start, span.token_end)):
            raise ValueError("physical row and actual span disagree")
        mappings = []
        for g, (table, spec) in enumerate(zip(tables, groups, strict=True)):
            block_size = spec.block_size
            blocks = table[i, : (span.token_end + block_size - 1) // block_size].tolist()
            actual = slots[g, lo:hi].tolist()
            if len(blocks) != (span.token_end + block_size - 1) // block_size:
                raise ValueError("short kernel block table")
            for pos, address in zip(positions[lo:hi], actual, strict=True):
                expected = blocks[pos // block_size] * block_size + pos % block_size
                if address != (expected if spec.uses_slot_mapping else -1):
                    raise ValueError("slot mapping disagrees with physical page")
            mappings.append(dict(block_size=block_size, blocks=blocks, slots=actual))
        rows.append(
            dict(
                rid=rid,
                request=tag(rid),
                physical_row=i,
                token_rows=[lo, hi],
                state_slot=int(batch.idx_mapping_np[i]),
                prefill=bool(span.prefill),
                pass_index=span.depth,
                start=span.token_start,
                end=span.token_end,
                groups=mappings,
            )
        )
    return dict(
        actual=n,
        padded=padded,
        seq_lens=batch.seq_lens[: len(ids)].tolist(),
        layouts={
            key: layout(getattr(batch, key))
            for key in ("input_ids", "positions", "seq_lens", "logits_indices")
        },
        shape=list(batch.input_ids.shape),
        order=list(map(tag, ids)),
        tokens=batch.input_ids[:n].tolist(),
        positions=positions,
        logits_indices=logits,
        rows=rows,
    )


class Round5HandoffObserver(Observer):
    def round5_handoff(self, enable, frontier=128, histories=None):
        if not enable:
            self._round5_stack.close()
            del self._round5_stack
            return True
        if hasattr(self, "_round5_stack") or frontier < 1:
            raise ValueError("invalid probe activation")
        runner = self.model_runner
        role = os.environ["RLT_PD_ROLE"]
        out = Path(os.environ["RLT_QUAL_OUTPUT"]) / f"round5-{role}"
        out.mkdir()
        stack = ExitStack()
        group_call = runner._execute_loop_group
        prepare = runner.prepare_attn
        active = {}

        committed = {}
        sampler = runner.sampler
        original_sample = type(sampler).__call__

        def sample(obj, logits, batch, *args, **kwargs):
            result = original_sample(obj, logits, batch, *args, **kwargs)
            if obj is not sampler:
                return result
            indices = batch.logits_indices.tolist()
            for i, rid in enumerate(batch.req_ids):
                if rid not in committed:
                    continue
                lo, hi = map(int, batch.cu_num_logits_np[i : i + 2])
                if hi != lo + 1:
                    raise ValueError("unexpected speculative logits")
                physical = indices[lo]
                position = int(batch.positions[physical])
                if position != committed[rid]:
                    raise ValueError("sampler row differs from committed span")
                row = tag(rid)
                observed = int(result.sampled_token_ids[i, 0])
                if not frontier - 1 <= position < frontier + 31:
                    raise ValueError("unexpected sample position")
                forced = None if histories is None else histories[row][position - frontier + 1]
                if row in (1, 4) and position in (127, 143 if row == 1 else 132):
                    vector = logits[lo].detach().float().cpu().numpy()
                    if (
                        vector.shape != (runner.model_config.get_vocab_size(),)
                        or int(vector.argmax()) != observed
                    ):
                        raise ValueError("actual greedy row differs from captured vocabulary")
                    with (out / f"logits-{row}-{position}.npy").open("xb") as f:
                        np.save(f, vector, allow_pickle=False)
                if forced is not None:
                    result.sampled_token_ids[i, 0] = forced
                with (out / "samples.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                request=row,
                                rid=rid,
                                position=position,
                                token_row=physical,
                                logits_row=lo,
                                observed=observed,
                                forced=forced,
                                order=[tag(r) for r in batch.req_ids],
                            )
                        ),
                        file=f,
                    )
            return result

        def record_state(row):
            snapshot(
                runner,
                row,
                frontier,
                out / f"request-{row['request']}",
                role,
                os.environ.get("RLT_PD_COLOCATED_CONTROL") != "1",
            )

        def inspect_batch(batch):
            result = prepare(batch)
            step = active["step"]
            record = capture_geometry(
                batch,
                *result,
                {s.request_id: s for s in step.spans},
                runner.kv_cache_config.kv_cache_groups,
            )
            active["geometry"] = record
            record.update(op=step.op.name, ns=monotonic_ns())
            for row in record["rows"]:
                if row["request"] not in (1, 4):
                    continue
                if role == "decode" and step.op.name == "PRELUDE" and row["start"] == frontier:
                    record_state(row)
                if (
                    role == "prefill"
                    and step.op.name == "CODA"
                    and row["end"] == frontier
                    and row["prefill"]
                ):
                    active["pending"].append(row)
            return result

        original_metadata = runner.model_state.prepare_attn

        def plan_metadata(*args, **kwargs):
            from round5_attention import planner_metadata

            result = original_metadata(*args, **kwargs)
            record = active["geometry"]
            if "attention" in record:
                raise ValueError("multiple metadata plans for one group")
            record["attention"] = planner_metadata(result)
            with (out / "geometry.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
            return result

        def group(step, *args, **kwargs):
            if active:
                raise ValueError("overlapping group callbacks")
            committed.clear()
            committed.update({s.request_id: s.token_end - 1 for s in step.spans if s.sample})
            active.update(step=step, pending=[])
            try:
                result = group_call(step, *args, **kwargs)
                if "attention" not in active.get("geometry", {}):
                    raise ValueError("missing worker attention plan")
                for row in active["pending"]:
                    record_state(row)
                return result
            finally:
                active.clear()

        try:
            if role == "decode":
                connector = runner._inkling_transfer
                original_receive = connector.no_forward

                def observe_receive(plan):
                    for rid, meta in plan.kv_connector_metadata.reqs_to_recv.items():
                        if meta.remote is None or tag(rid) not in (1, 4):
                            continue
                        with (out / f"read-plan-{tag(rid)}.json").open("x") as f:
                            json.dump(
                                dict(
                                    rid=rid,
                                    producer=meta.remote.request_id,
                                    engine=meta.remote.engine_id,
                                    generation=meta.remote.registration_generation,
                                    local=meta.local_block_ids,
                                    remote=meta.remote.block_ids,
                                ),
                                f,
                            )
                    return original_receive(plan)

                stack.enter_context(patch.object(connector, "no_forward", observe_receive))
            if os.environ.get("ROUND5_LAYER_TRACE") == "1":
                from round5_layers import target_rows, trace_layer

                model = runner.get_model().model
                original_layer = model._run_layer

                def traced_layer(*args, **kwargs):
                    g = active["geometry"]
                    offsets = [0] + [r["token_rows"][1] for r in g["rows"]]
                    targets = target_rows(g["order"], offsets, g["positions"])
                    return trace_layer(original_layer, out, targets, *args, **kwargs)

                stack.enter_context(patch.object(model, "_run_layer", traced_layer))
            stack.enter_context(patch.object(type(sampler), "__call__", sample))
            stack.enter_context(patch.object(runner.model_state, "prepare_attn", plan_metadata))
            stack.enter_context(patch.object(runner, "prepare_attn", inspect_batch))
            stack.enter_context(patch.object(runner, "_execute_loop_group", group))
        except BaseException:
            stack.close()
            raise
        self._round5_stack = stack
        return True
