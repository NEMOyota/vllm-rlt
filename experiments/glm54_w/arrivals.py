"""Controlled arrivals for single-batch and mixed prefill probes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from . import ablation_plan as ap


class Cohort:
    """Queue a whole starting group, then let the native scheduler choose its batches."""

    def __init__(self, engine, starters):
        self.engine = engine
        self.starters = starters
        self.submitted = 0
        self.streaming = set()
        self.ready = asyncio.Event()
        self.paused = True

    async def before_submit(self, index):
        # An intentional arrival delay must stay outside the new request's TTFT.
        if index >= self.starters:
            await self.ready.wait()

    async def generate(self, prompt, params, *, request_id, data_parallel_rank):
        lane = int(request_id.rsplit("-", 1)[1])
        if lane >= self.starters:
            async for output in self.engine.generate(
                prompt, params, request_id=request_id, data_parallel_rank=data_parallel_rank
            ):
                yield output
            return
        # Same request/collector API used by AsyncLLM.generate. Resuming on
        # submission of the last starter avoids a race with the EngineCore.
        queue = await self.engine.add_request(
            request_id, prompt, params, data_parallel_rank=data_parallel_rank
        )
        self.submitted += 1
        finished = False
        try:
            if self.submitted == self.starters:
                await self.engine.resume_generation()
                self.paused = False
            tokens = 0
            while not finished:
                output = queue.get_nowait() or await queue.get()
                finished = output.finished
                tokens += len(output.outputs[0].token_ids)
                if tokens >= 4 or finished:
                    self.streaming.add(lane)
                    if len(self.streaming) == self.starters:
                        self.ready.set()
                yield output
        finally:
            if not finished:
                await self.engine.abort(queue.request_id, internal=True)


@asynccontextmanager
async def arrivals(engine, case, *, whole_batch=False):
    if not whole_batch and case not in (
        *ap.PACKED_PROBES,
        ap.RAGGED,
        *ap.ARRIVALS,
        *ap.pure_plan.PROBES,
        *ap.SPLIT_PROBES,
        *ap.PW_PROBES,
        *ap.capacity.FILL,
        *ap.capacity.FOLLOWERS,
    ):
        yield engine, None
        return
    assert case.requests == case.concurrency
    starters = case.requests if whole_batch else case.requests - ap.followers(case)
    cohort = Cohort(engine, starters)
    await engine.pause_generation(mode="keep", clear_cache=False)
    try:
        yield cohort, cohort.before_submit
    finally:
        if cohort.paused:
            await engine.resume_generation()
