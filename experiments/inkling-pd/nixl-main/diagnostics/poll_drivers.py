"""Exercise pinned vLLM's real poll, completion and notification methods.

The test supplies the two-group allocator and a homogeneous single-reader
topology in place of device registration. NIXL owns all handle state.
Each call below is served by the same two private processes throughout.
"""

import queue
import time
from collections import Counter
from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import NixlKVConnectorStats


class AgentRPC:
    def __init__(self, call, record, producer):
        self.call = call
        self.record = record
        self.producer = producer

    def check_xfer_state(self, rid):
        value = self.call("state", rid=rid)["state"]
        self.record("native_poll", rid=rid, value=value)
        return value

    def get_xfer_telemetry(self, rid):
        result = self.call("stats", rid=rid)["stats"]
        self.record("telemetry", rid=rid, **result)
        return SimpleNamespace(**result)

    def release_xfer_handle(self, rid):
        reply = self.call("release", rid=rid)
        self.record("released_handle", rid=rid, outstanding=reply["outstanding"])

    def get_new_notifs(self):
        if not self.producer:
            return {}
        values = self.call("notify")["notifications"]
        if values:
            self.record("producer_notifications", messages=values)
        return {"agent": [x.encode() for x in values]}


class Homogeneous:
    """No cross-layout remap or post-conversion in this CPU transport test."""

    def get_engine_info(self, _):
        return SimpleNamespace(
            remote_block_size=4, remote_physical_blocks_per_logical=1
        )

    def block_size_ratio(self, size):
        assert size == 4
        return 1


class Poller:
    # Bind the pinned methods directly. An unexpected transfer failure fails
    # this success-path test rather than supplying synthetic completion events.
    get_transfer_results = NixlPullConnectorWorker.get_transfer_results
    _get_new_notifs = NixlPullConnectorWorker._get_new_notifs
    _pop_done_transfers = NixlPullConnectorWorker._pop_done_transfers
    _get_lease_lapsed_recvs = NixlPullConnectorWorker._get_lease_lapsed_recvs
    _is_remote_read_expired = NixlPullConnectorWorker._is_remote_read_expired
    _send_pending_recv_notifs = NixlPullConnectorWorker._send_pending_recv_notifs
    _sync_device_after_direct_recv = (
        NixlPullConnectorWorker._sync_device_after_direct_recv
    )

    def __init__(self, call, record, producer):
        self.nixl_wrapper = AgentRPC(call, record, producer)
        self.transfer_topo = Homogeneous()
        self.tp_rank = 0
        self._physical_blocks_per_logical_kv_block = 1
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False
        self.use_host_buffer = False
        self._engine_clock_offset = {}
        self._pending_recv_notifs = {}
        self._expired_send_reqs = set()
        self._replicated_pcp_done_sending = set()
        self._failed_recv_reqs = queue.SimpleQueue()
        self._recv_failures = set()
        self._recving_metadata = {}
        self._recving_transfers = {}
        self._reqs_to_process = set()
        self._reqs_to_send = {}
        self.expected_consumer_notifications_by_req = {}
        self.consumer_notification_counts_by_req = Counter()
        self.xfer_stats = NixlKVConnectorStats()


class Receipts:
    def __init__(self, call, record):
        self.call = call
        self.p = Poller(call, record, True)
        self.d = Poller(call, record, False)
        self.record = record

    def submit(self, metadata, pairs, gate):
        assert not self.p._reqs_to_process and not self.d._recving_transfers
        sources = {rid: m.remote.request_id for rid, m in metadata.items()}
        assert len(sources) == len(set(sources.values())) == len(pairs)
        self.p._reqs_to_process.update(sources.values())
        self.d._recving_metadata = dict(metadata)
        self.d._recving_transfers = {rid: [rid] for rid in sources}
        self.sources = set(sources.values())
        self.targets = set(sources)
        return self.call("submit", jobs=pairs, sources=sources, gate=gate)

    def check_pending(self):
        polled = self.d.get_transfer_results()
        assert (
            not polled.failed_recving
            and not polled.finished_recving
            and not polled.finished_sending
        )
        assert set(self.d._recving_transfers) == self.targets

    def drain(self):
        self.call("unblock")
        timeout = time.monotonic() + 25
        sent = set()
        received = set()
        while received != self.targets or sent != self.sources:
            if time.monotonic() > timeout:
                raise TimeoutError((sent, received))
            d = self.d.get_transfer_results()
            p = self.p.get_transfer_results()
            assert not (
                d.failed_recving
                or p.failed_recving
                or d.finished_sending
                or p.finished_recving
            )
            assert received.isdisjoint(d.finished_recving) and sent.isdisjoint(
                p.finished_sending
            )
            received.update(d.finished_recving)
            sent.update(p.finished_sending)
            assert sent <= self.sources and received <= self.targets
        assert (
            not self.p._reqs_to_process
            and not self.p.expected_consumer_notifications_by_req
        )
        assert not self.d._recving_transfers and not self.d._recving_metadata
        check = self.call("verify")
        assert not check["outstanding"]
        self.record(
            "native_drain", received=sorted(received), sent=sorted(sent), **check
        )
        return received, sent
