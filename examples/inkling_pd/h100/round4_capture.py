"""Isolated TP1 fixed-history evidence. Hooks are installed only for diagnostic waves."""

import inspect
import json
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch


def span_record(span):
    return dict(
        request=span.request_id,
        start=span.token_start,
        count=span.token_count,
        chunk=span.chunk_id,
        depth=span.depth,
        sample=span.sample,
    )


def locate(spans, tag, position, rows):
    offset = 0
    hit = None
    for s in spans:
        if tag in s.request_id and s.token_start <= position < s.token_end:
            if hit is not None:
                raise ValueError("ambiguous physical span")
            hit = offset + position - s.token_start
        offset += s.token_count
    return hit if offset == rows else None


def slice_inputs(inputs, index):
    # Preserve object identity. Native _project selects a fused path for aliased Q/K/V.
    parts = {id(x): x[index : index + 1] for x in inputs}
    return [parts[id(x)] for x in inputs]


def save_row(path, tensor):
    np.save(path, tensor.detach().float().cpu().numpy(), allow_pickle=False)


class Capture:
    def __init__(self, out, label, role, focus):
        self.root = out / "round4-capture"
        self.path = self.root / f"{label}-{role}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.role = role
        self.tag = f"qualhist{focus}end"
        self.focus = focus
        self.replayed = False

    def log(self, name, **fields):
        with (self.path / (name + ".jsonl")).open("a") as f:
            print(json.dumps(fields), file=f)

    def sampler(self, row, pos, index, logits, batch):
        # Store the entire vocabulary at every compared position. The first mismatch
        # can move when the runner is restarted.
        save_row(self.path / f"logits-{row}-{pos}.npy", logits[index])
        self.log(
            "geometry",
            row=row,
            position=pos,
            index=index,
            order=batch.req_ids,
            tokens=batch.num_tokens,
            padded=batch.num_tokens_after_padding,
            logits_indices=batch.logits_indices.tolist(),
            dtype=str(logits.dtype),
            token_ids=batch.input_ids[: batch.num_tokens].tolist(),
            positions=batch.positions[: batch.num_tokens].tolist(),
            seq_counts=batch.num_scheduled_tokens.tolist(),
        )

    @contextmanager
    def observe_group(self, runner, step):
        if not any(
            self.tag in s.request_id and s.token_start <= 127 < s.token_end for s in step.spans
        ):
            yield
            return
        layers = runner.get_model().model.layers
        with ExitStack() as stack:

            def activation(name, layer_id, value):
                if not isinstance(value, torch.Tensor) or value.ndim == 0:
                    return
                spans = step.ordered_spans
                index = locate(spans, self.tag, 127, value.shape[0])
                if index is None:
                    return
                depth = next(s.depth for s in spans if self.tag in s.request_id)
                stem = f"{step.op.name}-{depth}-{layer_id}-{name}"
                target = self.path / f"{stem}.npy"
                if target.exists():
                    raise ValueError(f"ambiguous second observation of {stem}")
                save_row(target, value[index])
                self.log("sequence", name=stem, dtype=str(value.dtype), shape=list(value.shape))
                self.log(
                    "activations",
                    name=stem,
                    shape=list(value.shape),
                    dtype=str(value.dtype),
                    index=index,
                )

            for i, layer in enumerate(layers):
                project = layer.attn._project

                def traced(q, k, v, original=project, layer_id=i):
                    result = original(q, k, v)
                    spans = step.ordered_spans
                    index = locate(spans, self.tag, 127, len(q))
                    self.log(
                        "projection",
                        op=step.op.name,
                        layer=layer_id,
                        ordered_spans=[span_record(s) for s in spans],
                        index=index,
                        shape=list(q.shape),
                        dtype=str(q.dtype),
                    )
                    if index is not None:
                        depth = next(s.depth for s in spans if self.tag in s.request_id)
                        stem = f"{step.op.name}-{depth}-{layer_id}"
                        for name, tensor in zip(
                            ("q", "r", "gate", "sink", "k", "v"), result, strict=True
                        ):
                            save_row(self.path / f"{stem}-{name}.npy", tensor[index])
                            self.log(
                                "sequence",
                                name=f"{stem}-{name}",
                                dtype=str(tensor.dtype),
                                shape=list(tensor.shape),
                            )
                        if (
                            layer_id == 0
                            and step.op.name == "PRELUDE"
                            and self.role == "prefill"
                            and not self.replayed
                        ):
                            self.replay(original, [q, k, v], index)
                            self.replayed = True
                    return result

                stack.enter_context(patch.object(layer.attn, "_project", traced))
                for obj, method, name in (
                    (layer.attn, "_attention", "attention"),
                    (layer.attn, "forward", "output-projection"),
                    (layer.attn_sconv, "conv_mix", "attn-short-conv"),
                    (layer.mlp_sconv, "conv_mix", "mlp-short-conv"),
                ):
                    fn = getattr(obj, method, None)
                    if fn is None:
                        continue

                    def capture(*args, original=fn, component=name, layer_id=i, **kwargs):
                        result = original(*args, **kwargs)
                        if component == "attention":
                            value = (
                                inspect.signature(original)
                                .bind(*args, **kwargs)
                                .arguments["output"]
                            )
                        else:
                            value = result
                        activation(component, layer_id, value)
                        if component == "mlp-short-conv" and args:
                            activation("mlp-before-mix", layer_id, args[0])
                        return result

                    stack.enter_context(patch.object(obj, method, capture))
            yield
            self.log("groups", op=step.op.name, spans=[span_record(s) for s in step.ordered_spans])

    def replay(self, project, inputs, index):
        # Both roles execute the same P-side prefix projection and same operands.
        # Common inputs are recorded once by the reference wave, which runs first.
        source = self.root / "common-layer0.pt"
        if self.label == "reference":
            unique = list({id(x): x for x in inputs}.values())
            if any(not x.is_contiguous() for x in unique) or len(
                {x.untyped_storage().data_ptr() for x in unique}
            ) != len(unique):
                self.log("common", status="BLOCKED", reason="cannot preserve this operand layout")
                return
            slots = {id(x): i for i, x in enumerate(unique)}
            torch.save(
                dict(
                    inputs=[x.detach().cpu() for x in unique],
                    slots=[slots[id(x)] for x in inputs],
                    index=index,
                ),
                source,
            )
        if not source.exists():
            self.log("common", status="BLOCKED", reason="missing reference operands")
            return
        record = torch.load(source, map_location="cpu", weights_only=True)
        unique = [x.to(inputs[0].device) for x in record["inputs"]]
        args = [unique[i] for i in record["slots"]]
        idx = record["index"]
        for label, data, row in (("full", args, idx), ("singleton", slice_inputs(args, idx), 0)):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                result = project(*data)
                torch.cuda.synchronize(inputs[0].device)
            kernels = sorted(
                {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
            )
            for name, tensor in zip(("q", "r", "gate", "sink", "k", "v"), result, strict=True):
                save_row(self.path / f"common-{label}-{name}.npy", tensor[row])
            self.log(
                "common",
                geometry=label,
                kernels=kernels,
                shape=list(data[0].shape),
                input_stride=list(data[0].stride()),
                dtype=str(data[0].dtype),
                allow_bf16_reduced_precision_reduction=str(
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                ),
            )
