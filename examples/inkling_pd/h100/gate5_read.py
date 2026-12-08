"""Verify native engine identity and window-level completed READ telemetry."""

import math
import re

from qualification_cases import Unobserved


def check_native_identity(identity):
    expected = dict(
        runner="vllm.v1.worker.gpu.model_runner",
        model="vllm.models.inkling2.nvidia.loop",
        model_class="Inkling2LoopForConditionalGeneration",
        passes=3,
        scheduler="vllm.v1.core.sched.scheduler.Scheduler",
        connector="vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector.NixlPullConnector",
        core_layers=list(range(6, 18)),
        shared_cache=False,
        eager=True,
        dtype="torch.bfloat16",
        visible_devices=1,
        capability=[9, 0],
    )
    for key, value in expected.items():
        if identity.get(key) != value:
            raise Unobserved(f"native {key}: expected {value!r}, observed {identity.get(key)!r}")
    if "H100" not in identity.get("gpu", ""):
        raise Unobserved(f"expected H100, observed {identity.get('gpu')!r}")


def read_delta(before, after, completed):
    """The pinned TP1 consumer exports one histogram series for completed transfers."""

    def sample(snapshot, metric):
        rows = re.findall(r"^vllm:" + metric + r"(?:\{[^\n]*\})?[ \t]+(\S+)", snapshot, re.M)
        if len(rows) != 1:
            raise Unobserved("missing or ambiguous D metric " + metric)
        value = float(rows[0])
        if not math.isfinite(value) or value < 0:
            raise Unobserved("invalid D metric " + metric)
        return value

    def delta(metric):
        return sample(after, metric) - sample(before, metric)

    reads = delta("nixl_bytes_transferred_count")
    size = delta("nixl_bytes_transferred_sum")
    duration = delta("nixl_xfer_time_seconds_sum")
    if (
        completed < 1
        or not reads.is_integer()
        or reads < completed
        or not size.is_integer()
        or size <= 0
        or duration <= 0
        or delta("nixl_xfer_time_seconds_count") != reads
    ):
        raise Unobserved("insufficient completed NIXL READ evidence on D")
    return dict(
        completed_transfers=int(reads), transferred_bytes=int(size), transfer_duration_s=duration
    )


def smoke(p, d, root, path):
    """A single untimed 128/8 request on an otherwise idle native pair."""
    import json
    import time

    import requests
    from bench import run_one

    def snapshot(name):
        resp = requests.get(d + "/metrics", timeout=10)
        resp.raise_for_status()
        (path / name).write_text(resp.text)
        return resp.text

    before = snapshot("d-start.prom")
    result = run_one(
        p, d, root, "native_pd", [100 + 17 * i for i in range(128)], 8, 0, tp=1, backend="nixl"
    )
    (path / "request.json").write_text(json.dumps(result))
    deadline = time.monotonic() + 10
    while True:
        try:
            proof = read_delta(before, snapshot("d-end.prom"), 1)
            break
        except Unobserved:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)
    (path / "native-read.json").write_text(json.dumps(proof, indent=2))
