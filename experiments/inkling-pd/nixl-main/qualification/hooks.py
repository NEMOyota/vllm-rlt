"""Loaded only in diagnostic workers. The transfer observer never changes a NIXL reply."""

import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from pd_audit import PDAudit


def folder():
    return Path(os.environ["PD261_OUT"])


def event(role, action, **fields):
    log = folder() / f"{role}.jsonl"
    data = dict(
        role=role, pid=os.getpid(), action=action, t=time.monotonic_ns(), **fields
    )
    with log.open("a") as f:
        f.write(json.dumps(data, separators=(",", ":")) + "\n")
    return data


class ObserveHTTP:
    """ASGI boundary for the keepalive control. No headers, URLs, peer IPs or prompt content logged."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/v1/completions":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        rid = headers.get(b"x-diagnostic-id", b"").decode("ascii", errors="replace")[
            :100
        ]
        role = "api-" + os.environ["PD261_ROLE"]
        event(role, "asgi", rid=rid, port=(scope.get("client") or [None, None])[1])

        async def tracked(msg):
            if msg["type"] == "http.response.start":
                event(role, "status", rid=rid, status=msg["status"])
            await send(msg)
            if msg["type"] == "http.response.body" and not msg.get("more_body", False):
                event(role, "sent", rid=rid)

        return await self.app(scope, receive, tracked)


class ReadObserver:
    def __init__(self, real, worker):
        self.real, self.worker = real, worker
        self.posted = {}
        self.by_rid = {}
        self.signaled = set()

    def __getattr__(self, name):
        return getattr(self.real, name)

    def transfer(self, handle, *a, **kw):
        t0 = time.monotonic_ns()
        result = self.real.transfer(handle, *a, **kw)
        self.posted[handle] = (t0, time.monotonic_ns())
        return result

    def check_xfer_state(self, handle):
        rid = next(
            (k for k, v in self.worker._recving_transfers.items() if handle in v), None
        )
        if rid and handle not in self.by_rid:
            t0, t1 = self.posted[handle]
            self.by_rid[handle] = rid
            event("worker", "post", rid=rid, handle=str(handle), start=t0, returned=t1)
        t0 = time.monotonic_ns()
        value = self.real.check_xfer_state(handle)
        if rid:
            event("worker", "poll", rid=rid, handle=str(handle), start=t0, state=value)
            if value == "PROC" and rid not in self.signaled:
                self.signaled.add(rid)
                marker(rid).touch()
        return value

    def release_xfer_handle(self, handle):
        result = self.real.release_xfer_handle(handle)
        rid = self.by_rid.pop(handle, None)
        self.posted.pop(handle, None)
        if rid:
            event("worker", "handle_free", rid=rid, handle=str(handle))
        return result


def marker(rid):
    return folder() / ("proc-" + hashlib.sha256(rid.encode()).hexdigest())


def physical(r, b, output):
    tables, slots = output
    n = int(b.num_tokens)
    live = int(b.num_reqs)
    if live != 1:
        raise ValueError("unexpected multi-request entry in isolated logits replay")
    row = int(b.idx_mapping[0].item())
    sizes = [int(r.block_tables.num_blocks.np[i, row]) for i in range(len(tables))]
    if not sizes or any(
        s <= 0 or s > t.shape[1] for s, t in zip(sizes, tables, strict=True)
    ):
        raise ValueError("incomplete group table")
    return dict(
        requests=live,
        padded_requests=int(b.num_reqs_after_padding),
        live=n,
        physical=int(b.num_tokens_after_padding),
        rows=[row],
        lengths=b.seq_lens[:live].tolist(),
        query_start=b.query_start_loc[: live + 1].tolist(),
        positions=b.positions[:n].tolist(),
        tokens=b.input_ids[:n].tolist(),
        logits_indices=b.logits_indices.tolist(),
        slots=slots[:, :n].tolist(),
        tables=[t[0, :s].tolist() for t, s in zip(tables, sizes, strict=True)],
        slot_shape=list(slots.shape),
        table_shapes=[list(t.shape) for t in tables],
    )


class Qualification(PDAudit):
    def observe_read(self, active):
        r = self.model_runner
        w = r._transfer.kv_connector.connector_worker
        if active:
            assert not isinstance(w.nixl_wrapper, ReadObserver)
            w.nixl_wrapper = ReadObserver(w.nixl_wrapper, w)
        probe = w.nixl_wrapper
        result = {
            "handles": len(probe.posted),
            "recving": len(w._recving_transfers),
            "metadata": len(w._recving_metadata),
            "notifications": len(w._pending_recv_notifs),
        }
        if not active:
            w.nixl_wrapper = probe.real
        return result

    def observe_case(
        self, active, key="", history=None, length=0, native=False, local=False
    ):
        import numpy as np
        import torch

        if not active:
            return self.pd_observe(False)
        role = os.environ["PD261_ROLE"]
        path = folder() / key / ("local" if local else "split")
        if not path.resolve().is_relative_to(folder().resolve()) or not path.is_dir():
            raise ValueError("invalid capture path")
        self.pd_observe(True, True, not local and not native, None, False)
        hooks = self._pd_hooks
        data = self._pd_telemetry
        r = self.model_runner
        sample = r.model_state.compute_sample_logits
        prepare = r.prepare_attn
        geometry = data["geometry"] = []
        vectors = data["vectors"] = []

        def prep(b):
            outputs = prepare(b)
            geometry.append(physical(r, b, outputs))
            return outputs

        def logits(*args, **kw):
            value = sample(*args, **kw)
            if value is None or not value.numel():
                return value
            if value.ndim != 2 or value.shape[0] != 1 or not geometry:
                raise ValueError("unexpected row or missing geometry")
            j = int(geometry[-1]["positions"][-1]) + 1 - length
            if j < 0:
                return value
            expected = (1 if role == "D" else 0) + len(vectors)
            if j != expected or j > len(history):
                raise ValueError(f"sample position {j}, expected {expected}")
            arr = value.detach()[0].float().cpu().contiguous().numpy()
            if not np.isfinite(arr).all():
                raise ValueError("non-finite model logits")
            f = path / f"{role}-t{j}.npy"
            with f.open("xb") as fd:
                np.save(fd, arr, allow_pickle=False)
            vectors.append(
                dict(
                    position=j,
                    source_dtype=str(value.dtype),
                    shape=list(value.shape),
                    file=str(f.relative_to(folder().parent)),
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                )
            )
            # Capture first. Force only the common prefix, never the disputed position.
            if j == len(history):
                return value
            fixed = torch.full_like(value, -torch.inf)
            fixed[0, history[j]] = 0
            return fixed

        hooks.enter_context(patch.object(r, "prepare_attn", prep))
        hooks.enter_context(
            patch.object(r.model_state, "compute_sample_logits", logits)
        )
        return True
