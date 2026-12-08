"""Diagnostic hooks for the pinned V2 native Inkling TP1 runner."""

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


class Round5NativeObserver(NativeBatchObserver):
    def round5_model_geometry(self):
        runner = self.model_runner
        inner = runner.get_model().model
        core = inner.loop_core
        return dict(
            core=[core.start, core.stop],
            layers=len(inner.layers),
            passes=inner.config.num_loop_passes,
            cache_groups=[
                dict(layers=list(group.layer_names), spec=repr(group.kv_cache_spec))
                for group in runner.kv_cache_config.kv_cache_groups
            ],
        )

    def round5_observe(self, on):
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

        def visit(i, pass_idx, stack, *args, **kwargs):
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
            result = sample(obj, logits, batch, *args, **kwargs)
            for s in step["samples"]:
                s["chosen"] = int(result.sampled_token_ids[s["request_row"], 0])
            append(out / "worker.jsonl", step)
            step = None
            return result

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(runner, "prepare_attn", attention))
            hooks.enter_context(patch.object(inner, "_run_layer", visit))
            hooks.enter_context(patch.object(type(runner.sampler), "__call__", sampler))
            self._round5_stack = hooks.pop_all()
        return True
