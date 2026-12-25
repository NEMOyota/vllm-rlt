"""Bounded, serial A/A checks against the private native server for this run."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import time
from itertools import zip_longest
from pathlib import Path
from typing import Any

PROMPTS = ("The first five positive even numbers are 2, 4,", "请继续写下去，一、二、三、四、")
MAX_TOKENS = 16
REPEATS = 3


class CheckFailed(Exception):
    """Only pass script-defined codes here. Exception messages otherwise stay local."""


def token_ids(value: Any) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or not all(type(i) is int and i >= 0 for i in value)
    ):
        raise CheckFailed("invalid_token_ids")
    return value


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


class Client:
    def __init__(self, port: int, model: str, key: str, run: Path, timeout: int):
        self.port, self.model, self.key, self.run, self.timeout = port, model, key, run, timeout

    def request(
        self, route: str, payload: dict | None = None, timeout: float | None = None
    ) -> dict:
        # A direct connection never follows redirects or system HTTP proxy settings.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout or self.timeout)
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        try:
            conn.request(
                "GET" if payload is None else "POST",
                route,
                None if payload is None else json.dumps(payload),
                headers,
            )
            response = conn.getresponse()
            body = response.read(1_000_001)
            if response.status != 200:
                (self.run / "http-error.log").write_bytes(body)
                raise CheckFailed(f"http_{response.status}")
            if len(body) > 1_000_000:
                raise CheckFailed("oversize_http_response")
            return {} if route == "/health" else json.loads(body)
        finally:
            conn.close()

    def ready(self, timeout: float) -> bool:
        try:
            self.request("/health", timeout=timeout)
        except (OSError, http.client.HTTPException, CheckFailed):
            return False
        self.check_model(timeout)
        return True

    def check_model(self, timeout: float | None = None) -> None:
        listing = self.request("/v1/models", timeout=timeout)
        if [m["id"] for m in listing["data"]] != [self.model]:
            raise CheckFailed("served_model_mismatch")

    def smoke(self, metrics: dict[str, Any]) -> None:
        rows = metrics["repeats"] = []
        metrics["requests_started"] = 0
        for case, prompt in enumerate(PROMPTS):
            encoded = self.request("/tokenize", {"model": self.model, "prompt": prompt})
            ids = token_ids(encoded["tokens"])
            payload = {
                "model": self.model,
                "prompt": ids,
                "add_special_tokens": False,
                "max_tokens": MAX_TOKENS,
                "temperature": 0,
                "seed": 0,
                "return_token_ids": True,
                "logprobs": 1,
                "stream": False,
            }
            for repeat in range(REPEATS):
                metrics["requests_started"] += 1
                start = time.monotonic()
                result = self.request("/v1/completions", payload)
                elapsed = round(time.monotonic() - start, 4)
                (self.run / f"sample-{case}-{repeat}.json").write_text(json.dumps(result))
                if result.get("model") != self.model or len(result["choices"]) != 1:
                    raise CheckFailed("completion_identity")
                choice = result["choices"][0]
                tokens = token_ids(choice["token_ids"])
                if token_ids(choice["prompt_token_ids"]) != ids:
                    raise CheckFailed("prompt_ids_changed")
                reason = choice["finish_reason"]
                if (
                    reason not in ("stop", "length")
                    or len(tokens) > MAX_TOKENS
                    or (reason == "length" and len(tokens) != MAX_TOKENS)
                    or result["usage"]["completion_tokens"] != len(tokens)
                    or result["usage"]["prompt_tokens"] != len(ids)
                ):
                    raise CheckFailed("invalid_completion_accounting")
                if not isinstance(choice["text"], str) or not choice["text"].strip():
                    raise CheckFailed("empty_completion")
                scores = choice["logprobs"]["token_logprobs"]
                if len(scores) != len(tokens) or not all(
                    type(x) in (float, int) and math.isfinite(x) and x > -9999 for x in scores
                ):
                    raise CheckFailed("invalid_selected_logits")
                if repeat == 0:
                    reference, logits, stop = tokens, scores, reason
                mismatch = next(
                    (i for i, (a, b) in enumerate(zip_longest(reference, tokens)) if a != b), None
                )
                common = len(tokens) if mismatch is None else mismatch
                rows.append(
                    {
                        "case": case,
                        "repeat": repeat,
                        "prompt_sha256": token_hash(ids),
                        "output_sha256": token_hash(tokens),
                        "tokens": len(tokens),
                        "finish": reason,
                        "request_s": elapsed,
                        "first_divergence": mismatch,
                        "matched_prefix": common,
                        "selected_logit_max_abs": max(
                            (abs(logits[i] - scores[i]) for i in range(common)), default=None
                        )
                        if repeat
                        else None,
                    }
                )
                if mismatch is not None or reason != stop:
                    raise CheckFailed("native_repeat_diverged")
