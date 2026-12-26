"""Local, live evidence for one isolated GLM depth job. No device calls."""

from __future__ import annotations

import faulthandler
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

# The controller reports independently of the driver. Stack samples are private
# diagnostics, never a trigger to cancel, retry or extend a request.
HEARTBEAT_S = 30
STACK_SAMPLE_S = 4 * HEARTBEAT_S
TOKEN_INTERVAL = 16
PROGRESS_INTERVAL_S = 10


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def driver_stacks(run: Path, job: str):
    """Only used in the dedicated job process, never in the TP workers."""
    with (run / f"{job}-stacks.log").open("ab") as log:
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log.write(f"Periodic samples every {STACK_SAMPLE_S}s from {started}.\n".encode())
        log.flush()
        faulthandler.dump_traceback_later(STACK_SAMPLE_S, repeat=True, file=log)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


class DepthProgress:
    """Publish completed checkpoints separately from raw, unvalidated engine output."""

    def __init__(self, run: Path, job: str, info: dict):
        self.run = run
        self.job = job
        self.info = info
        self.started = time.monotonic()
        self.fields: dict[str, Any] = {}

    def start(self, stage: str, **fields) -> None:
        self.stage_start = time.monotonic()
        self.fields = dict(stage=stage, **fields)
        if "active_depth" in self.info:
            self.fields["depth"] = self.info["active_depth"]
        self.steps = self.tokens = self.reported_tokens = 0
        self.get_output_s = self.observer_s = 0.0
        self.first_token: float | None = None
        self.last_token: float | None = None
        self.record("start")

    def record(self, event: str, **fields) -> None:
        self.fields.update(fields)
        if self.steps:
            self.fields.update(engine_steps=self.steps, engine_tokens=self.tokens)
        self.updated = time.monotonic()
        self.reported_tokens = self.tokens
        snapshot = self.info["progress"] = dict(
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed_s=round(self.updated - self.started, 3),
            stage_s=round(self.updated - self.stage_start, 3),
            event=event,
            **self.fields,
        )
        with (self.run / f"{self.job}-progress.jsonl").open("a") as log:
            log.write(json.dumps(snapshot, allow_nan=False) + "\n")
        atomic_json(self.run / f"{self.job}.json", self.info)

    @contextmanager
    def observe(self, llm):
        """LLM.generate returns FINAL_ONLY. Tap the host lists already returned by V1."""
        core = getattr(llm.llm_engine, "engine_core", None)
        get_output = getattr(core, "get_output", None)
        self.info["engine_observer"] = False
        if not callable(get_output):
            yield
            return

        with (
            (self.run / f"{self.job}-tokens.jsonl").open("a", buffering=1) as local,
            ExitStack() as hooks,
        ):

            def observed(*args, **kwargs):
                before = time.monotonic()
                batch = get_output(*args, **kwargs)
                returned = time.monotonic()
                if "case" not in self.fields:
                    return batch
                self.get_output_s += returned - before
                ids = [i for output in batch.outputs for i in output.new_token_ids]
                self.steps += 1
                self.tokens += len(ids)
                if ids:
                    if self.first_token is None:
                        self.first_token = returned
                    self.last_token = returned
                    # The probe has exactly one request in flight. Never export
                    # these IDs or treat unfinished output as a scored answer.
                    row = dict(
                        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        stage_s=round(returned - self.stage_start, 6),
                        stage=self.fields["stage"],
                        case=self.fields["case"],
                        **({"depth": self.fields["depth"]} if "depth" in self.fields else {}),
                        offset=self.tokens - len(ids),
                        token_ids=ids,
                    )
                    local.write(json.dumps(row) + "\n")
                # Replay already checkpoints each completed single-token request.
                if self.fields["stage"] != "replay" and (
                    self.steps == 1
                    or (ids and not self.reported_tokens)
                    or self.tokens - self.reported_tokens >= TOKEN_INTERVAL
                    or time.monotonic() - self.updated >= PROGRESS_INTERVAL_S
                ):
                    self.record("engine")
                self.observer_s += time.monotonic() - returned
                return batch

            try:
                hooks.enter_context(patch.object(core, "get_output", observed))
            except (AttributeError, TypeError):
                # Other engine clients may have read-only instance attributes.
                # Stage, case and replay checkpoints remain available.
                pass
            else:
                self.info["engine_observer"] = True
            yield
