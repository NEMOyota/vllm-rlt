"""Admission control for one tagged diagnostic C8 wave. Only installed for fixed history."""

import json
import os
import re
import time
from pathlib import Path

from audit import AuditScheduler

from vllm_rlt.core.scheduler import LoopScheduler


class OrderedWave:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        role = os.environ["RLT_PD_ROLE"]
        self.schedule_path = Path(os.environ["RLT_QUAL_OUTPUT"]) / f"{role}-schedule.jsonl"
        replay = os.environ.get("ROUND5_REPLAY_FROM")
        self.plan = (
            [
                json.loads(s)
                for s in (Path(replay) / self.schedule_path.name).read_text().splitlines()
            ]
            if replay
            else []
        )
        self.cursor = 0
        self.pending_wave = {}
        self.wave_started = False
        self.trace = Path(os.environ["RLT_QUAL_OUTPUT"]) / (
            os.environ["RLT_PD_ROLE"] + "-admission.jsonl"
        )

    def schedule(self, *args, **kwargs):
        budget = self.max_num_scheduled_tokens
        if self.wave_started and self.cursor < len(self.plan):
            target = self.plan[self.cursor]
            self.max_num_scheduled_tokens = min(
                budget, sum(s["end"] - s["start"] for s in target["spans"])
            )
        try:
            output = super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = budget
        if not self.wave_started or not output.spans:
            return output
        spans = []
        for s in output.spans:
            match = re.search(r"round5-qualhist([0-7])end", s.request_id)
            if not match:
                raise ValueError("unexpected active request in isolated replay")
            spans.append(
                dict(
                    request=int(match[1]),
                    start=s.token_start,
                    end=s.token_end,
                    depth=s.depth,
                    sample=s.sample,
                    prefill=s.prefill,
                )
            )
        with self.schedule_path.open("a") as f:
            print(json.dumps(dict(op=output.op.name, spans=spans)), file=f)
        self.cursor += 1
        return output

    def note(self, event, request):
        with self.trace.open("a") as f:
            print(
                json.dumps(dict(event=event, rid=request.request_id, ns=time.monotonic_ns())),
                file=f,
            )

    def add_request(self, request):
        match = re.search(r"round5-qualhist([0-7])end", request.request_id)
        if not match:
            return super().add_request(request)
        row = int(match[1])
        if row in self.pending_wave or self.wave_started:
            raise ValueError("duplicate target in fixed wave")
        self.note("arrival", request)
        self.pending_wave[row] = request
        if len(self.pending_wave) == 8:
            self.wave_started = True
            for i in range(8):
                req = self.pending_wave.pop(i)
                self.note("enqueue", req)
                super().add_request(req)


class FixedPD(OrderedWave, AuditScheduler):
    pass


class FixedColocated(OrderedWave, LoopScheduler):
    pass
