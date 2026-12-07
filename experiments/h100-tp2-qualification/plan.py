"""Immutable test matrix, service arguments and reference hashes."""

import json
from pathlib import Path

KIT = Path(__file__).resolve().parent
SSD = Path("/opt/rlt-runtime")
HEAD = "74cbb7363e616e41691ca4f61d158af3e96f6a28"
BASE = "704326a12f8a5ca5fc2cd3bdcbd04456931534d5"
VLLM = "6b013f57739fd3d7d3d009921b5391b27825cc49"
MODEL = "657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2"
SPARSE = [1, 2, 4, 8, 16, 32, 64, 128]
WIDTHS = [1, 2, 3, 5, 6, 7, 9, 17, 33, 65]
CORE = ["mixed8", "azure64", "dynamic128"]
FULL = CORE + ["azure8", "azure16", "azure32", "dynamic16", "dynamic32", "dynamic64"]
GATES = [
    "preflight",
    "tp1",
    "correctness",
    "performance",
    "graph-cost",
    "lifecycle",
    "fail-stop",
]


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def matrix(opt):
    jobs = []

    def add(gate, arm="C", budget="memory", **kw):
        if opt.gate in ("all", gate) or gate == "preflight":
            jobs.append(dict(gate=gate, arm=arm, budget=budget, **kw))

    add("preflight")
    waves = {"quick": ["mixed8"], "core": CORE, "full": FULL}[opt.profile]
    if opt.workload:
        waves = [w for w in waves if w in opt.workload]
        if not waves:
            raise ValueError("workload outside selected profile")
    rounds = [0] if opt.profile == "quick" else [0, 1, 2]
    for budget in opt.kv_budget or ["memory", "fixed"]:
        if budget == "same-kv":
            add(
                "performance",
                "C",
                budget,
                modes=["A", "B", "C"],
                rounds=rounds,
                waves=["mixed8", "dynamic16", "dynamic32", "dynamic64", "dynamic128"],
                diagnostic="mixed8",
                role="same-kv",
            )
            continue
        for arm in "CBD" if opt.shared_sparse else "ABDC":
            if opt.arm and arm not in opt.arm:
                continue
            modes = ["A", "C"] if opt.shared_sparse and arm == "C" else [arm]
            add(
                "performance",
                arm,
                budget,
                modes=modes,
                waves=waves,
                rounds=rounds,
                diagnostic=waves[0],
                role="shared" if len(modes) == 2 else "independent",
            )
        if opt.shared_sparse:
            for arm in "AC":
                add(
                    "performance",
                    arm,
                    budget,
                    modes=[arm],
                    waves=[waves[0]],
                    rounds=[0],
                    diagnostic=waves[0],
                    role="production-check",
                )
    for arm in ("D", "U", "A"):
        for eager in (True, False):
            add("tp1", arm, tp=1, eager=eager)
    for arm in ("A", "B", "C", "D", "U"):
        add("correctness", arm)
    add("correctness", "C", kind="sync")
    add("graph-cost")
    for arm in ("A", "C"):
        for kind in ("pressure", "forced", "cancel"):
            add("lifecycle", arm, kind=kind)
    add("fail-stop")
    return jobs


def service_args(job, port, opt):
    arm, gate = job["arm"], job["gate"]
    native = arm == "D"
    tp = job.get("tp", 2)
    sizing = (
        list(range(1, 129)) if arm == "B" or job.get("role") == "same-kv" else SPARSE
    )
    if tp == 1:
        sizing = [1, 2, 4, 8, 16]
    if gate == "graph-cost":
        sizing = sorted(set(SPARSE + WIDTHS))
    compile_cfg = dict(
        mode=0,
        cudagraph_mode="FULL_AND_PIECEWISE",
        use_breakable_cudagraph=True,
        prefill_cudagraph_capture_token_sizes=[16, 64, 128],
        decode_cudagraph_capture_request_sizes=sizing,
    )
    args = [
        "vllm" if native else str(SSD / "scripts/vllm-rlt"),
        "serve",
        str(SSD / "models/inkling-mini-varloop"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "inkling",
        "--language-model-only",
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        "1152" if job.get("kind") == "pressure" else "4608",
        "--max-num-seqs",
        "16" if tp == 1 else "64" if job.get("kind") == "pressure" else "128",
        "--max-num-batched-tokens",
        "512",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--seed",
        "0",
        "--gpu-memory-utilization",
        "0.90",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--generation-config",
        "vllm",
        "--no-async-scheduling"
        if job.get("kind") in ("cancel", "sync")
        else "--async-scheduling",
        "--hf-overrides",
        json.dumps(dict(text_config=dict(loop_num_passes=3, loop_share_cache=False))),
    ]
    if job.get("eager"):
        args += ["--enforce-eager"]
    else:
        args += ["--compilation-config", json.dumps(compile_cfg)]
    if gate == "fail-stop":
        args += ["--disable-custom-all-reduce"]
    if arm == "C":
        args += ["--additional-config", '{"rlt_tp_decode_padding":true}']
    if job["budget"] in ("roomy", "fixed"):
        blocks = 3072 if job["budget"] == "fixed" else opt.roomy_blocks
        args += [
            "--no-enable-extensible-kv-cache",
            "--num-gpu-blocks-override",
            str(blocks),
            "--kv-cache-memory-bytes",
            str(4000000000 if job["budget"] == "fixed" else opt.roomy_bytes),
        ]
    if job.get("kind") == "pressure":
        args += [
            "--no-enable-extensible-kv-cache",
            "--kv-cache-memory-bytes",
            "2300000000",
        ]
    if job.get("kind") == "forced":
        args += ["--scheduler-cls", "audit_sched.ForceAuditScheduler"]
    if job.get("kind") == "cancel":
        args += ["--scheduler-cls", "audit_sched.GateSyncScheduler"]
    ext = (
        "witness.Metadata"
        if gate == "performance"
        else ("witness.Native" if native else "plugin_probe.Plugin")
    )
    return args + ["--worker-extension-cls", ext]


def source(arm):
    return (
        None
        if arm == "D"
        else SSD / "repos" / ("rlt-upstream" if arm == "U" else "rlt-tp-padding")
    )
