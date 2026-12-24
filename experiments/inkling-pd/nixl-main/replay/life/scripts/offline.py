"""CPU-only harness regression. Does not claim model, CUDA or transfer correctness."""

import asyncio
import json
import tempfile
from pathlib import Path

import httpx
from launch import config, dry
from lifetime import evaluate
from measure import Runner, counts
from plan import ARMS, OPTIONS, ROOT, W, cfg, formals, get_plans, warm
from profiling import options
from proxy import generate


async def exercise():
    dry()
    inputs = get_plans()
    assert sum(W[k]["count"] for k in W) == 1048
    for name in W:
        a0 = inputs[name + "-0"]
        assert inputs[name + "-1"] == inputs[name + "-2"] == a0
        assert len(inputs["warm-" + name]["requests"]) == 8
        if name.startswith("W7"):
            assert (
                inputs[name + "-0"]["requests"]
                == inputs[name.replace("W7-c32", "W6-c8") + "-0"]["requests"]
            )
    for mode in ["full", "ops"]:
        kw = options(mode, "w")["profiler_kwargs"]
        for k in ["record_shapes", "profile_memory", "with_stack"]:
            assert kw[k] == (mode == "full")
    for a in OPTIONS:
        for role in ["P", "D"]:
            t = cfg(a, role)
            cmd, env = config(a, role, ROOT)
            assert env["CUDA_VISIBLE_DEVICES"] == ("0" if role == "P" else "1")
            assert cmd[cmd.index("--num-gpu-blocks-override") + 1] == str(t["blocks"])
            if not t["dual"]:
                d = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                assert d["kv_connector_extra_config"].get("rlt_graph_padding", False) == t["pad"]
                assert d["kv_connector"] == "NixlConnector"
    assert (
        counts('vllm:nixl_xfer_time_seconds_count{x="q"} 44\n')["nixl_xfer_time_seconds_count"]
        == 44
    )
    seen = {}
    mode = "ok"

    async def dispatch(req):
        msg = json.loads(req.content)
        assert msg["model"] == "inkling" and msg["return_token_ids"]
        assert req.url.path == "/v1/completions"
        if not msg.get("stream"):
            assert (
                req.url.host == "p"
                and msg["max_tokens"] == 1
                and msg["kv_transfer_params"] == {"do_remote_decode": True}
            )
            if mode == "eos-at-p":
                return httpx.Response(
                    200, json={"choices": [{"token_ids": [9], "finish_reason": "stop"}]}
                )
            i = len(seen)
            d = dict(
                do_remote_prefill=True,
                remote_num_tokens=len(msg["prompt"]) + int(mode == "bad"),
                lease=i,
            )
            seen[i] = (msg["prompt"], d)
            return httpx.Response(
                200,
                json={
                    "choices": [{"token_ids": [7], "finish_reason": "length"}],
                    "kv_transfer_params": d,
                },
            )
        if params := msg.get("kv_transfer_params"):
            orig, proof = seen.pop(params["lease"])
            assert req.url.host == "d" and msg["prompt"] == orig + [7] and params == proof
        cap = msg["max_tokens"]
        ids = [5] * min(cap, 3) if not msg["ignore_eos"] else [4] * cap
        body = (
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {"token_ids": ids, "finish_reason": "length" if len(ids) == cap else "stop"}
                    ]
                }
            )
            + "\n\ndata: [DONE]\n\n"
        )
        return httpx.Response(200, text=body)

    with tempfile.TemporaryDirectory() as tmp:
        async with httpx.AsyncClient(transport=httpx.MockTransport(dispatch)) as client:
            root = Path(tmp)
            got = 0
            windows = 0
            for a in ARMS:
                sub = root / a
                sub.mkdir()
                r = Runner(a, sub, {"P": "http://p", "D": "http://d"}, client)
                for k in formals(a):
                    # All original timing offsets validated, no real waiting in offline pass.
                    s = r.plans[k]
                    assert all(
                        abs(x["arrival"] - (i / s["rate"] if s["rate"] else 0)) < 1.0e-9
                        for i, x in enumerate(s["requests"])
                    )
                    if s["rate"]:
                        s.update(rate=0, requests=[dict(x, arrival=0) for x in s["requests"]])
                    if warm(k):
                        await r.window(warm(k), "mock")
                    rows = await r.window(k, "mock")
                    assert all(x["status"] == "PASS" and x["handoff"] == (a != "H") for x in rows)
                    assert not seen
                    got += len(rows)
                    windows += 1
            assert got == 18120 and windows == 555
            for mode in ["eos-at-p", "bad"]:
                try:
                    out = [
                        v async for v in generate(client, "http://p", "http://d", [82, 32], 4, True)
                    ]
                    assert mode == "eos-at-p" and out == [[9]]
                except RuntimeError:
                    assert mode == "bad"
            print("Mock driver validated", windows, "formal windows and", got, "requests")
    # A delayed DONE and a poll started before cancellation must never count as a live abort.
    for state, start, n in [("DONE", 60, 0), ("PROC", 20, 0), ("PROC", 60, 1)]:
        z = [
            dict(role="D", case="t", rid="a", action="accepted", t=50, admitted=True, pages=[1]),
            dict(role="worker", case="t", rid="a", action="poll", t=90, start=start, state=state),
        ]
        assert evaluate(z, "t")["late_proc"] == n
    print("PASS OFFLINE ONLY", len(OPTIONS), "services", len(OPTIONS) * 2, "roles")


if __name__ == "__main__":
    asyncio.run(exercise())
