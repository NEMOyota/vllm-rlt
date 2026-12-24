"""Run from the root of an Inkling PD checkout. No network or GPU needed."""

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

sched = Path("vllm_rlt/core/pd_nixl.py")
runner = Path("vllm_rlt/worker/model_runner.py").read_text()
adapter = Path("vllm_rlt/models/inkling2/pd.py")
assert not any(
    Path(n).exists()
    for n in [
        "vllm_rlt/core/pd.py",
        "vllm_rlt/worker/pd.py",
        "vllm_rlt/core/pd_receipt.py",
        "tests/plugin/test_pd.py",
        "tests/plugin/test_pd_receipt.py",
    ]
)
for x in [
    sched,
    adapter,
    Path("docs/inkling-pd.md"),
    *Path("examples/inkling_pd").glob("*"),
    *Path("tests/plugin").glob("test_pd*.py"),
]:
    if not x.is_file():
        continue
    assert (
        re.search(
            r"\b(?:tmpfs|safetensors|InklingPDScheduler|handoffs|handoff_failed|ReceiptAuthority|ticket|UnixStreamServer|RLT_PD_ROLE|RLT_PD_ROOT|known_to_worker|24|2304)\b",
            x.read_text(),
            re.I,
        )
        is None
    ), x
tree = ast.parse(sched.read_text())
calls = [
    n
    for n in ast.walk(tree)
    if isinstance(n, ast.Call)
    and isinstance(n.func, ast.Attribute)
    and n.func.attr == "_release_finished_request"
]
assert len(calls) == 4 and all(
    "was_admitted" in [k.arg for k in c.keywords] for c in calls
)
assert (
    "InklingNixlScheduler" not in runner
    and runner.count("self._transfer.no_forward(") == 1
)
assert "cfg.kv_role" in sched.read_text()
print(
    "PASS removed file transport, native role, runner dispatch and four was_admitted call sites"
)
with tempfile.TemporaryDirectory() as path:
    stub = Path(path) / "vllm-rlt"
    stub.write_text(
        '#!/usr/bin/env python3\nimport os,sys,json\nprint(json.dumps([sys.argv[1:], os.getenv("VLLM_NIXL_SIDE_CHANNEL_HOST"),os.getenv("VLLM_NIXL_SIDE_CHANNEL_PORT")]))\n'
    )
    stub.chmod(0o700)
    for role, kv_role, mode, port in [
        ("prefill", "kv_producer", "PIECEWISE", 8100),
        ("decode", "kv_consumer", "FULL_DECODE_ONLY", 8101),
    ]:
        for tp in (1, 2, 4):
            for policy in ("eager", "exact", "padding"):
                env = dict(
                    PATH=path + ":" + os.environ["PATH"],
                    MODEL_DIR="/mock/inkling",
                    CUDA_VISIBLE_DEVICES=",".join(map(str, range(tp))),
                    TP_SIZE=str(tp),
                    HTTP_HOST="192.0.2.1",
                    VLLM_NIXL_SIDE_CHANNEL_HOST="192.0.2.2",
                    VLLM_NIXL_SIDE_CHANNEL_PORT=str(port + 91),
                )
                if policy != "eager":
                    env.update(RLT_GRAPH_SIZES="1,2,4,8")
                if policy == "padding":
                    env.update(RLT_GRAPH_PADDING="true")
                args, host, p = json.loads(
                    subprocess.check_output(
                        ["bash", "examples/inkling_pd/serve.sh", role, str(port)],
                        env=env,
                    )
                )

                def field(k):
                    return args[args.index(k) + 1]

                assert (
                    host == env["VLLM_NIXL_SIDE_CHANNEL_HOST"]
                    and p == str(port + 91)
                    and field("--host") == env["HTTP_HOST"]
                    and field("--port") == str(port)
                )
                assert (
                    field("--tensor-parallel-size") == str(tp)
                    and "--no-async-scheduling" in args
                )
                assert ("--enforce-eager" in args) == (policy == "eager")
                cfg = json.loads(field("--kv-transfer-config"))
                assert (
                    cfg["kv_connector"] == "NixlConnector" and cfg["kv_role"] == kv_role
                )
                assert cfg["kv_connector_extra_config"]["rlt_graph_padding"] == (
                    policy == "padding"
                )
                if policy != "eager":
                    assert (
                        json.loads(field("--compilation-config"))["cudagraph_mode"]
                        == mode
                    )
                print("PASS launcher arguments", role, "tp", tp, policy)
