"""Admission control used only by the Round 5 isolated native service."""

import json
import os
from pathlib import Path

from native_batch_probe import append, request_key
from vllm.v1.core.sched.scheduler import Scheduler


class NativeReplayScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace_dir = Path(os.environ["NATIVE_BATCH_OUT"])
        self.plans = json.loads((self.trace_dir / "waves.json").read_bytes())
        self.pending_wave = {}
        self.wave_name = None
        self.replay_steps = []
        self.cursor = 0

    def add_request(self, request):
        wave, row = request_key(request.request_id)
        if wave == "warm":
            return super().add_request(request)
        plan = self.plans[wave]
        append(
            self.trace_dir / "admission.jsonl",
            dict(wave=wave, event="arrive", row=row, rid=request.request_id),
        )
        if (
            self.wave_name not in (None, wave)
            or row not in plan["rows"]
            or row in self.pending_wave
        ):
            raise ValueError("unexpected diagnostic admission")
        self.wave_name = wave
        self.pending_wave[row] = request
        if len(self.pending_wave) == len(plan["rows"]):
            self.cursor = 0
            self.replay_steps = []
            if plan.get("replay_from"):
                source = self.trace_dir / f"{plan['replay_from']}-allocations.json"
                self.replay_steps = json.loads(source.read_bytes())
                if not self.replay_steps:
                    raise ValueError("empty recorded replay schedule")
            for logical in plan["rows"]:
                super().add_request(self.pending_wave.pop(logical))
                append(
                    self.trace_dir / "admission.jsonl",
                    dict(wave=wave, event="enqueue", row=logical),
                )
            self.wave_name = None

    def schedule(self, *args, **kwargs):
        expected = self.replay_steps[self.cursor] if self.cursor < len(self.replay_steps) else None
        budget = self.max_num_scheduled_tokens
        try:
            if expected:
                target = sum(n for _, n in expected)
                if not 0 < target <= budget:
                    raise ValueError("recorded replay budget exceeds the worker limit")
                self.max_num_scheduled_tokens = target
            result = super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = budget
        counts = result.num_scheduled_tokens
        if counts:
            pairs = [(request_key(rid), count) for rid, count in counts.items()]
            waves = {key[0] for key, _ in pairs}
            if len(waves) != 1:
                raise ValueError("scheduler mixed independent waves")
            wave = waves.pop()
            if wave != "warm":
                actual = [[key[1], count] for key, count in pairs]
                append(
                    self.trace_dir / "schedule.jsonl",
                    dict(wave=wave, allocations=actual, planned=expected),
                )
                self.cursor += 1
        return result
