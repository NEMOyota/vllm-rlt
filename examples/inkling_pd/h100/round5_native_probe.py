"""Diagnostic hooks for the pinned V2 native Inkling TP1 runner."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from native_batch_probe import NativeBatchObserver, append, request_key


def layout(tensor):
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        offset=tensor.storage_offset(),
    )


def replay_idle_slots(states, capture):
    """Restore only the order of a completely free allocator in an isolated wave."""
    before = list(states.free_indices)
    pool = list(range(states.max_num_reqs))
    if states.req_id_to_index or states.index_to_req_id or sorted(before) != pool:
        raise ValueError("native request slots not drained at wave boundary")
    if capture is not None:
        if sorted(capture) != pool:
            raise ValueError("incompatible captured free slots")
        states.free_indices[:] = capture
    return before


class Round5NativeObserver(NativeBatchObserver):
    def round5_model_geometry(self):
        runner = self.model_runner
        inner = runner.get_model().model
        core = inner.loop_core
        return dict(
            core=[core.start, core.stop],
            layers=len(inner.layers),
            passes=inner.config.num_loop_passes,
            vocab_size=runner.model_config.get_vocab_size(),
            cache_groups=[
                dict(
                    layers=list(group.layer_names),
                    block_size=group.block_size,
                    writes=group.uses_slot_mapping,
                    sliding_window=group.sliding_window_reach,
                    specs={name: repr(spec) for name, spec in group.kv_cache_specs.items()},
                )
                for group in runner.kv_cache_config.kv_cache_groups
            ],
        )

    def round5_observe(self, on, wave=None):
        if not on:
            self._round5_stack.close()
            del self._round5_stack
            return True
        if hasattr(self, "_round5_stack"):
            raise RuntimeError("Round 5 probe already attached")
        runner = self.model_runner
        inner = runner.get_model().model
        prepare, layer, sample = (
            runner.prepare_attn,
            inner._run_layer,
            type(runner.sampler).__call__,
        )
        out = Path(os.environ["NATIVE_BATCH_OUT"])
        step = None
        step_index = 0
        fixed_file = out / "fixed-prefixes.json"
        fixed = json.loads(fixed_file.read_text()) if fixed_file.exists() else None

        active_visit = None
        metadata_ids = {}

        def attention(batch):
            nonlocal step, step_index
            tables, writes = prepare(batch)
            if step is not None:
                raise ValueError("previous forward had no sampling boundary")
            tags = [request_key(rid) for rid in batch.req_ids]
            waves = {tag[0] for tag in tags}
            if len(waves) != 1:
                raise ValueError("expected a single diagnostic wave")
            step = dict(
                wave=waves.pop(),
                index=step_index,
                ids=list(batch.req_ids),
                order=[t[1] for t in tags],
                slots=batch.idx_mapping_np[: len(tags)].tolist(),
                actual=int(batch.num_tokens),
                padded=int(batch.num_tokens_after_padding),
                offsets=batch.query_start_loc_np[: len(tags) + 1].tolist(),
                tokens=batch.input_ids.tolist(),
                positions=batch.positions.tolist(),
                seq_lens=batch.seq_lens[: len(tags)].tolist(),
                gather=batch.logits_indices.tolist(),
                visits=[],
                layouts={
                    key: layout(getattr(batch, key))
                    for key in ("input_ids", "positions", "seq_lens", "logits_indices")
                },
            )
            step_index += 1
            # Preserve the raw worker tables. Unused table tails are not live state.
            path = out / f"tables-{step['wave']}-{step['index']}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    writes=writes.detach().cpu().numpy(),
                    **{f"group{i}": t.detach().cpu().numpy() for i, t in enumerate(tables)},
                )
            step["tables"] = path.name
            return tables, writes

        def plan_metadata(*args, **kwargs):
            from round5_attention import planner_metadata

            result = original_metadata(*args, **kwargs)
            step["attention"] = planner_metadata(result)
            metadata_ids.clear()
            metadata_ids.update({id(m): step["attention"]["owners"][k] for k, m in result.items()})
            if wave is not None:
                step["attention_consumers"] = []
            return result

        def visit(i, pass_idx, stack, *args, **kwargs):
            nonlocal active_visit
            active_visit = (i, pass_idx)
            try:
                return observe_layer(i, pass_idx, stack, *args, **kwargs)
            finally:
                active_visit = None

        def observe_layer(i, pass_idx, stack, *args, **kwargs):
            owner = inner.layers[i].conv_states[pass_idx]
            step["visits"].append(
                dict(
                    layer=i,
                    pass_index=pass_idx,
                    owner=owner.prefix,
                    cache=layout(owner.kv_cache),
                    hidden=layout(stack),
                )
            )
            if os.environ.get("ROUND5_LAYER_TRACE") == "1":
                from round5_layers import target_rows, trace_layer

                targets = target_rows(step["order"], step["offsets"], step["positions"])
                return trace_layer(
                    layer, out / step["wave"], targets, i, pass_idx, stack, *args, **kwargs
                )
            return layer(i, pass_idx, stack, *args, **kwargs)

        def sampler(obj, logits, batch, *args, **kwargs):
            nonlocal step
            if obj is not runner.sampler:
                return sample(obj, logits, batch, *args, **kwargs)
            if step is None or step["ids"] != list(batch.req_ids):
                raise ValueError("sampler and forward batches disagree")
            step["samples"] = []
            for i, row in enumerate(step["order"]):
                lo, hi = map(int, batch.cu_num_logits_np[i : i + 2])
                if hi != lo + 1:
                    raise ValueError("expected one native greedy logit row per request")
                token_row = step["gather"][lo]
                pos = step["positions"][token_row]
                if (row, pos) in ((0, 127), (1, 143), (4, 132)):
                    path = out / f"logits-{step['wave']}-{row}-{pos}.npy"
                    with path.open("xb") as stream:
                        np.save(
                            stream, logits[lo].detach().float().cpu().numpy(), allow_pickle=False
                        )
                    step["samples"].append(
                        dict(
                            request=row,
                            request_row=i,
                            position=pos,
                            token_row=token_row,
                            logits_row=lo,
                            file=path.name,
                            dtype=str(logits.dtype),
                        )
                    )
            if os.environ.get("ROUND5_CAPTURE_STATE") == "1":
                from round5_state import snapshot

                with np.load(out / step["tables"], allow_pickle=False) as tables:
                    for i, row in enumerate(step["order"]):
                        if row not in (1, 4) or step["seq_lens"][i] != 128:
                            continue
                        mapping = dict(
                            request=row,
                            rid=step["ids"][i],
                            physical_row=i,
                            state_slot=step["slots"][i],
                            wave=step["wave"],
                            step=step["index"],
                            groups=[
                                dict(
                                    blocks=tables[f"group{g}"][
                                        i, : (128 + group.block_size - 1) // group.block_size
                                    ].tolist()
                                )
                                for g, group in enumerate(runner.kv_cache_config.kv_cache_groups)
                            ],
                        )
                        snapshot(
                            runner,
                            mapping,
                            128,
                            out / f"state-{step['wave']}-request-{row}",
                            "native",
                            False,
                        )
            result = sample(obj, logits, batch, *args, **kwargs)
            for s in step["samples"]:
                s["chosen"] = int(result.sampled_token_ids[s["request_row"], 0])
            if fixed is not None:
                for i, row in enumerate(step["order"]):
                    pos = step["positions"][step["gather"][i]]
                    index = pos - 127
                    if index < 0:
                        continue  # partial prompt, no committed sample
                    value = fixed[row][index]
                    result.sampled_token_ids[i, 0] = value
                    for s in step["samples"]:
                        if s["request"] == row:
                            s["forced"] = value
            append(out / "worker.jsonl", step)
            step = None
            return result

        with ExitStack() as hooks:
            if wave is not None:
                from vllm.models.inkling2.nvidia import attention as inkling

                plans = json.loads((out / "waves.json").read_bytes())
                replay = plans[wave].get("replay_from")
                states = runner.req_states
                allocate = states.add_request
                first = True

                def add_request(req_id, *args, **kwargs):
                    nonlocal first
                    if request_key(req_id)[0] != wave:
                        raise ValueError("unexpected allocation in isolated wave")
                    if first:
                        captured = (
                            json.loads((out / f"{replay}-initial-slots.json").read_text())
                            if replay
                            else None
                        )
                        before = replay_idle_slots(states, captured)
                        (out / f"{wave}-initial-slots.json").write_text(
                            json.dumps(states.free_indices)
                        )
                        append(
                            out / "slot-events.jsonl",
                            dict(
                                wave=wave,
                                event="boundary",
                                before=before,
                                after=list(states.free_indices),
                            ),
                        )
                        first = False
                    result = allocate(req_id, *args, **kwargs)
                    append(
                        out / "slot-events.jsonl",
                        dict(
                            wave=wave,
                            event="allocate",
                            request=req_id,
                            slot=states.req_id_to_index[req_id],
                        ),
                    )
                    return result

                original_get = inkling.Inkling2AttentionMetadata.__getattribute__

                def attr(obj, name):
                    if name == "scheduler_metadata" and active_visit is not None:
                        step["attention_consumers"].append(
                            dict(event="read", visit=active_visit, plan=metadata_ids.get(id(obj)))
                        )
                    return original_get(obj, name)

                def probe_kernel(name, fn):
                    def observed(*args, **kwargs):
                        if active_visit is not None:
                            step["attention_consumers"].append(
                                dict(
                                    event="kernel",
                                    visit=active_visit,
                                    kernel=name,
                                    num_splits=kwargs.get("num_splits"),
                                )
                            )
                        return fn(*args, **kwargs)

                    return observed

                hooks.enter_context(patch.object(states, "add_request", add_request))
                hooks.enter_context(
                    patch.object(inkling.Inkling2AttentionMetadata, "__getattribute__", attr)
                )
                for name in ("rel_decode_attention", "rel_attention"):
                    hooks.enter_context(
                        patch.object(inkling, name, probe_kernel(name, getattr(inkling, name)))
                    )
            original_metadata = runner.model_state.prepare_attn
            hooks.enter_context(patch.object(runner.model_state, "prepare_attn", plan_metadata))
            hooks.enter_context(patch.object(runner, "prepare_attn", attention))
            hooks.enter_context(patch.object(inner, "_run_layer", visit))
            hooks.enter_context(patch.object(type(runner.sampler), "__call__", sampler))
            self._round5_stack = hooks.pop_all()
        return True
