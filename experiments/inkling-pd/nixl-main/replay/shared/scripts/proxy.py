"""In-process trusted router. No HTTP body supplied by benchmark clients can choose peers."""

import json
import time
from collections.abc import AsyncIterator

import httpx


async def data_lines(stream):
    # The wire uses LF or CRLF. Text splitlines also splits on U+0085,
    # U+2028 and U+2029, which are legal inside a JSON string.
    pending = b""
    async for chunk in stream.aiter_bytes():
        pieces = (pending + chunk).split(b"\n")
        pending = pieces.pop()
        for part in pieces:
            yield part.removesuffix(b"\r").decode("utf-8")
    if pending:
        yield pending.removesuffix(b"\r").decode("utf-8")


async def generate(
    client: httpx.AsyncClient,
    prefill: str,
    decode: str | None,
    prompt: list[int],
    count: int,
    allow_eos: bool = False,
    trace: dict | None = None,
) -> AsyncIterator[list[int]]:
    if not prompt or count < 1:
        raise ValueError("invalid length")
    trace = {} if trace is None else trace
    body = dict(
        model="inkling",
        prompt=prompt,
        max_tokens=count,
        temperature=0,
        ignore_eos=not allow_eos,
        return_token_ids=True,
    )
    endpoint = prefill
    trace["handoff"] = False
    if decode and count > 1:
        result = await client.post(
            prefill + "/v1/completions",
            json={**body, "max_tokens": 1, "kv_transfer_params": {"do_remote_decode": True}},
        )
        result.raise_for_status()
        payload = result.json()
        p = payload["choices"][0]
        first = p["token_ids"]
        params = payload.get("kv_transfer_params")
        if len(first) != 1:
            raise RuntimeError("P did not sample exactly once")
        trace["p_finish"] = p.get("finish_reason")
        trace["p_return"] = time.perf_counter()
        # A producer EOS requires no further decode. A residual source lease expires natively.
        if allow_eos and p.get("finish_reason") == "stop":
            trace.update(finish_reason="stop", source_lease=bool(params))
            yield first
            return
        if (
            not params
            or params.get("do_remote_prefill") is not True
            or params.get("remote_num_tokens") != len(prompt)
        ):
            raise RuntimeError("invalid transfer frontier")
        body.update(prompt=prompt + first, max_tokens=count - 1, kv_transfer_params=params)
        trace["handoff"] = True
        endpoint = decode
        yield first
    trace["submit_stream"] = time.perf_counter()
    async with client.stream(
        "POST", endpoint + "/v1/completions", json={**body, "stream": True}
    ) as stream:
        stream.raise_for_status()
        async for line in data_lines(stream):
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                return
            payload = json.loads(line[6:])
            if "error" in payload:
                raise RuntimeError("stream error")
            for choice in payload["choices"]:
                if reason := choice.get("finish_reason"):
                    trace["finish_reason"] = reason
                if ids := choice.get("token_ids"):
                    yield ids
        raise RuntimeError("incomplete generation stream")
