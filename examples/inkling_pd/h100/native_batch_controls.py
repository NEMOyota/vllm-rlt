"""One-token C1/C4/C8 controls on one native vLLM Inkling service."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prompts():
    return [[(j * 17 + i * 113) % 10000 + 100 for j in range(128)] for i in range(8)]


def plan():
    waves = [("a0", 1), ("b0", 4), ("c0", 8)]
    for i in range(1, 11):
        repeats = [(f"d{i}", 4), (f"e{i}", 8)]
        waves.extend(repeats if i % 2 else reversed(repeats))
        if i in (5, 10):
            waves.append((f"a{i}", 1))
    return waves


def run_wave(url, wave, width, fixed):
    barrier = threading.Barrier(width, timeout=30)

    def submit(i):
        body = dict(
            model="inkling",
            prompt=fixed[i],
            request_id=f"nb-{wave}-r{i}end",
            max_tokens=1,
            ignore_eos=True,
            temperature=0,
            seed=0,
            add_special_tokens=False,
            stream=False,
            return_token_ids=True,
        )
        barrier.wait()
        response = requests.post(url + "/v1/completions", json=body, timeout=(10, 180))
        response.raise_for_status()
        data = response.json()
        (choice,) = data["choices"]
        tokens = choice["token_ids"]
        if choice["prompt_token_ids"] != fixed[i]:
            raise ValueError("server token IDs differ from the frozen prompt")
        if len(tokens) != 1 or data["usage"]["prompt_tokens"] != len(fixed[i]):
            raise ValueError("server returned an unexpected token count")
        return dict(row=i, request_id=body["request_id"], response_id=data["id"], token=tokens[0])

    with ThreadPoolExecutor(width) as pool:
        return list(pool.map(submit, range(width)))


def geometry(steps, sample, fixed, width, wave):
    """Validate every prompt chunk, including rows that did not share the target's step."""
    seen = [[] for _ in range(width)]
    signature = []
    matched = 0
    for step in steps:
        order = step["order"]
        offsets = step["offsets"]
        if (
            not order
            or len(set(order)) != len(order)
            or len(offsets) != len(order) + 1
            or offsets[0] != 0
            or offsets[-1] != step["actual"]
            or step["shape"] != [step["padded"]]
            or step["padded"] < step["actual"]
            or len(step["slots"]) != len(order)
            or len(step["ids"]) != len(order)
            or len(step["logits_indices"]) != len(order)
            or len(step["tokens"]) != len(step["positions"])
            or len(step["tokens"]) != step["actual"]
        ):
            raise ValueError("invalid physical layout")
        ranges = []
        for i, row in enumerate(order):
            if not 0 <= row < width or f"nb-{wave}-r{row}end" not in step["ids"][i]:
                raise ValueError("unexpected logical request identity")
            lo, hi = offsets[i : i + 2]
            pos = step["positions"][lo:hi]
            start = len(seen[row])
            if (
                hi <= lo
                or pos != list(range(start, start + hi - lo))
                or step["tokens"][lo:hi] != fixed[row][start : start + hi - lo]
            ):
                raise ValueError("scheduled inputs differ from frozen prompt or chunk order")
            seen[row].extend(pos)
            ranges.append([pos[0], pos[-1]])
            if row == 0 and pos[-1] == len(fixed[0]) - 1:
                if (
                    sample["rid"] != step["ids"][i]
                    or sample["row"] != i
                    or sample["logits_row"] != i
                    or sample["logits_index"] != hi - 1
                    or step["logits_indices"][i] != hi - 1
                ):
                    raise ValueError("target sampling row is not its final physical token")
                matched += 1
        if 0 in order:
            signature.append(
                dict(
                    order=order,
                    slots=step["slots"],
                    ranges=ranges,
                    offsets=offsets,
                    actual=step["actual"],
                    padded=step["padded"],
                    logits_indices=step["logits_indices"],
                )
            )
    if matched != 1 or any(len(s) != len(fixed[i]) for i, s in enumerate(seen)):
        raise ValueError("missing target sample or incomplete prompt coverage")
    return signature


def compare_logits(x, y):
    if (
        x.shape != y.shape
        or x.ndim != 1
        or x.dtype != np.float32
        or y.dtype != np.float32
        or any(
            np.isnan(v).any() or np.isposinf(v).any() or np.isfinite(v).sum() < 2 for v in (x, y)
        )
    ):
        raise ValueError("invalid captured vocabulary")
    common = np.isfinite(x) & np.isfinite(y)
    distance = np.abs(x[common].astype("f8") - y[common])
    return dict(
        bitwise_equal=bool(np.array_equal(x.view("u4"), y.view("u4"))),
        changed_mask_tokens=int(np.count_nonzero(np.isfinite(x) != np.isfinite(y))),
        max_finite_abs=float(distance.max()) if distance.size else None,
    )


def summarize(out, fixed):
    def load(name):
        return json.loads((out / name).read_bytes())

    def jsonl(name):
        return [json.loads(s) for s in (out / name).read_text().splitlines()]

    samples = jsonl("samples.jsonl")
    steps = jsonl("steps.jsonl")
    off, on = (load(name + ".json") for name in ("off", "on"))
    waves = plan()
    keys = {wave for wave, _ in waves}
    if (
        set(on) != keys
        or set(off) != keys
        or {s["wave"] for s in samples} != keys
        or len(samples) != len(keys)
        or {s["wave"] for s in steps} != keys
    ):
        raise ValueError("incomplete or unexpected waves")
    by_wave = {s["wave"]: s for s in samples}
    base = np.load(out / "a0.npy", allow_pickle=False)
    result = {}
    groups = defaultdict(list)
    shapes = set()
    for wave, width in waves:
        if any([r["row"] for r in mode[wave]] != list(range(width)) for mode in (off, on)):
            raise ValueError("incomplete HTTP request set")
        sample = by_wave[wave]
        sig = geometry([s for s in steps if s["wave"] == wave], sample, fixed, width, wave)
        x = np.load(out / (wave + ".npy"), allow_pickle=False)
        metrics = compare_logits(base, x)
        if (
            len(sample["shape"]) != 2
            or sample["shape"][1] != x.size
            or not 0 <= sample["logits_row"] < sample["shape"][0]
            or not 0 <= sample["sampled"] < x.size
            or sample["sampled"] != on[wave][0]["token"]
            or x[sample["sampled"]] != np.max(x)
        ):
            raise ValueError("greedy HTTP result, sampler or logits disagree")
        top = np.argsort(-x, kind="stable")[:2]
        layout = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
        shapes.add(tuple((s["actual"], s["padded"], tuple(s["offsets"])) for s in sig))
        groups[layout].append(wave)
        result[wave] = dict(
            width=width,
            target_token=sample["sampled"],
            off_token=off[wave][0]["token"],
            top2=top.tolist(),
            margin=float(x[top[0]]) - float(x[top[1]]),
            fp32_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            vs_a0=metrics,
            target_geometry=layout,
            target_steps=sig,
        )
    per_width = {}
    for width in (1, 4, 8):
        names = [wave for wave, n in waves if n == width]
        per_width[width] = dict(
            waves=len(names),
            off_target_tokens=[result[w]["off_token"] for w in names],
            on_target_tokens=[result[w]["target_token"] for w in names],
            distinct_target_layouts=len({result[w]["target_geometry"] for w in names}),
        )
    return dict(
        by_width=per_width,
        target_shape_contrast="OBSERVED" if len(shapes) > 1 else "UNOBSERVED",
        distinct_target_shapes=len(shapes),
        uninstrumented_target_tokens_vary=len({v["off_token"] for v in result.values()}) > 1,
        instrumented_target_tokens_vary=len({v["target_token"] for v in result.values()}) > 1,
        instrumented_target_logits_vary=len({v["fp32_sha256"] for v in result.values()}) > 1,
        waves=result,
        identical_recorded_geometry=[
            dict(waves=members, distinct_vectors=len({result[w]["fp32_sha256"] for w in members}))
            for members in groups.values()
            if len(members) > 1
        ],
        distinct_recorded_target_geometries=len(groups),
        off_on_target_mismatches=[
            w for w in result if result[w]["target_token"] != result[w]["off_token"]
        ],
    )


def run(args, experiment=None):
    sys.path.insert(0, str(HERE.parent))
    from check import rpc, wait_for_idle
    from round4_ports import record, wait_free
    from run import launch, ready

    fixed = prompts()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = "round5-native-" if experiment else "native-batch-"
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    print(out, flush=True)
    save(out / "prompts.json", fixed)
    source = Path(os.environ["MODEL_DIR"]).resolve(strict=True)
    if source.is_relative_to(Path("/workspace")):
        raise ValueError("expected model on the local SSD")
    if not version("vllm").startswith("0.35.0rc0"):
        raise ValueError("expected pinned vLLM 0.35.0rc0")
    for line in (HERE / "model-sha256.txt").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        with (source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("model file changed: " + name)
    env = {
        **os.environ,
        "VLLM_PLUGINS": "",
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "VLLM_SERVER_DEV_MODE": "1",
        "PYTHONPATH": str(HERE),
        "NATIVE_BATCH_OUT": str(out),
        "HF_HUB_OFFLINE": "1",
    }
    cmd = [
        sys.executable,
        "-c",
        "from vllm.entrypoints.cli.main import main; main()",
        "serve",
        str(source),
        "--served-model-name",
        "inkling",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        "1",
        "--enforce-eager",
        "--language-model-only",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--no-enable-extensible-kv-cache",
        "--max-model-len",
        "4608",
        "--max-num-seqs",
        "12",
        "--max-num-batched-tokens",
        "512",
        "--gpu-memory-utilization",
        "0.89",
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--dtype",
        "bfloat16",
        "--hf-overrides",
        '{"text_config":{"loop_num_passes":3,"loop_share_cache":false}}',
        "--worker-extension-cls",
        "native_batch_probe.NativeBatchObserver",
    ]
    url = f"http://127.0.0.1:{args.port}"
    if experiment:
        experiment.configure(cmd, env, out, fixed)
    portlog = out / "ports.jsonl"
    save(
        out / "launch.json",
        dict(
            argv=cmd,
            gpu=args.gpu,
            plan=experiment.plan if experiment else plan(),
            vllm=version("vllm"),
            checkpoint_files=(HERE / "model-sha256.txt").read_text().splitlines(),
            prompt_sha256=hashlib.sha256((out / "prompts.json").read_bytes()).hexdigest(),
            git=subprocess.check_output(
                ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )
    wait_free(portlog, args.port, "A", "before", out)
    try:
        with ExitStack() as stack:
            proc = launch(stack, cmd, out / "server.log", env)
            ready(url, proc)
            record(portlog, [args.port], "listening", out)
            (identity,) = rpc(url, method="native_batch_identity")
            save(out / "identity.json", identity)
            if (
                identity["runner"] != "vllm.v1.worker.gpu.model_runner"
                or identity["visible_devices"] != 1
                or identity["capability"] != [9, 0]
                or "H100" not in identity["gpu"]
                or identity["model"] != "vllm.models.inkling2.nvidia.loop"
                or identity["model_class"] != "Inkling2LoopForConditionalGeneration"
                or identity["inner_class"] != "Inkling2LoopModel"
                or identity["passes"] != 3
                or identity["shared_cache"]
                or not identity["eager"]
                or identity["dtype"] != "torch.bfloat16"
            ):
                raise ValueError("native model, device or resolved loop settings differ")
            run_wave(url, "warm", 8, fixed)
            wait_for_idle([url])
            if experiment:
                experiment.execute(url, out, fixed)
                return out
            for mode in ("off", "on"):
                if mode == "on":
                    rpc(url, True, method="native_batch_probe")
                rows = {}
                try:
                    for wave, width in plan():
                        rows[wave] = run_wave(url, wave, width, fixed)
                        save(out / (mode + ".json"), rows)
                        wait_for_idle([url])
                finally:
                    if mode == "on":
                        rpc(url, False, method="native_batch_probe")
    finally:
        wait_free(portlog, args.port, "A", "after", out)
    save(out / "summary.json", summarize(out, fixed))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=20480)
    run(parser.parse_args())
