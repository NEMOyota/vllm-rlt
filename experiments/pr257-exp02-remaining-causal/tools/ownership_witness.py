"""Observe before/after references at the existing audited native scheduler eviction."""

import os, json
from pathlib import Path
from lifecycle_probe import Sync as Base


class Sync(Base):
    def _preempt_request(self, state):
        kv = self._kv_cache_manager
        rid = state.request.request_id
        pages = sorted({i for g in kv.get_block_ids(rid) for i in g if i > 0})

        def refs():
            others = {
                r: sorted({i for g in kv.get_block_ids(r) for i in g if i in wanted})
                for r in self._request_states
                if r != rid
            }
            return dict(
                ref_cnt=[kv.block_pool.blocks[i].ref_cnt for i in pages],
                other_request_references={k: v for k, v in others.items() if v},
                victim_groups=kv.get_block_ids(rid),
            )

        wanted = set(pages)
        before = refs()
        result = super()._preempt_request(state)
        after = refs()
        with (Path(os.environ["QUAL_DATA"]) / "eviction-refs.jsonl").open("a") as f:
            print(
                json.dumps(dict(victim=rid, pages=pages, before=before, after=after)),
                file=f,
            )
        return result
