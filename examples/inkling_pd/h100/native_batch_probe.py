"""Read-only worker extension for the pinned single-GPU native Inkling runner."""

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


def request_key(rid):
    match = re.search(r"nb-([a-z0-9]+)-r([0-7])end", rid)
    if not match:
        raise ValueError(f"unexpected request in diagnostic service: {rid}")
    return match[1], int(match[2])


def append(path, row):
    with path.open("a") as stream:
        print(json.dumps(row), file=stream)


class NativeBatchObserver:
    def native_batch_identity(self):
        runner = self.model_runner
        model = runner.get_model()
        inner = model.model
        config = inner.config
        return dict(
            runner=type(runner).__module__,
            model=type(model).__module__,
            model_class=type(model).__name__,
            inner_class=type(inner).__name__,
            passes=config.num_loop_passes,
            shared_cache=config.loop_share_cache,
            dtype=str(runner.model_config.dtype),
            eager=runner.model_config.enforce_eager,
            gpu=torch.cuda.get_device_name(),
            visible_devices=torch.cuda.device_count(),
            gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
            capability=list(torch.cuda.get_device_capability()),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )

    def native_batch_probe(self, on):
        if not on:
            self._native_batch_stack.close()
            del self._native_batch_stack
            return True
        if hasattr(self, "_native_batch_stack"):
            raise RuntimeError("probe already active")
        runner = self.model_runner
        prepare = runner.prepare_inputs
        sampler = runner.sampler
        original = type(sampler).__call__
        out = Path(os.environ["NATIVE_BATCH_OUT"])

        def observe_inputs(*args, **kwargs):
            batch = prepare(*args, **kwargs)
            ids = list(batch.req_ids)
            tags = [request_key(rid) for rid in ids]
            if not tags or len({wave for wave, _ in tags}) != 1:
                raise ValueError("empty or overlapping waves")
            append(
                out / "steps.jsonl",
                dict(
                    wave=tags[0][0],
                    ids=ids,
                    order=[row for _, row in tags],
                    actual=int(batch.num_tokens),
                    padded=int(batch.num_tokens_after_padding),
                    shape=list(batch.input_ids.shape),
                    offsets=batch.query_start_loc_np[: len(ids) + 1].tolist(),
                    slots=batch.idx_mapping_np[: len(ids)].tolist(),
                    tokens=batch.input_ids[: batch.num_tokens].tolist(),
                    positions=batch.positions[: batch.num_tokens].tolist(),
                    logits_indices=batch.logits_indices.tolist(),
                ),
            )
            return batch

        def observe_sample(obj, logits, batch, *args, **kwargs):
            if obj is not sampler:
                return original(obj, logits, batch, *args, **kwargs)
            captures = []
            for i, rid in enumerate(batch.req_ids):
                wave, row = request_key(rid)
                if row != 0:
                    continue
                start, end = map(int, batch.cu_num_logits_np[i : i + 2])
                for j in range(start, end):
                    index = int(batch.logits_indices[j])
                    if int(batch.positions[index]) != 127:
                        continue
                    path = out / (wave + ".npy")
                    with path.open("xb") as stream:
                        np.save(
                            stream, logits[j].detach().float().cpu().numpy(), allow_pickle=False
                        )
                    captures.append(
                        dict(
                            wave=wave,
                            rid=rid,
                            row=i,
                            logits_row=j,
                            logits_index=index,
                            dtype=str(logits.dtype),
                            shape=list(logits.shape),
                        )
                    )
            result = original(obj, logits, batch, *args, **kwargs)
            for sample in captures:
                sample["sampled"] = int(result.sampled_token_ids[sample["row"], 0])
                append(out / "samples.jsonl", sample)
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(runner, "prepare_inputs", observe_inputs))
            stack.enter_context(patch.object(type(sampler), "__call__", observe_sample))
            self._native_batch_stack = stack.pop_all()
        return True
