"""Reuse the pinned vLLM bench serve CLI and unmodified async client within one process.

Each window calls serve.main() with a fresh namespace, tokenizer, session, seed, warmups
and metrics. The two extra percentiles belong to the same response stream.
"""

import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "inputs" / "ShareGPT-W67-Inkling"
PLANS = ROOT / "plans"
GROUPS = {
    "W1": (128, 128, ((1, 8), (1, 64))),
    "W2": (128, 128, ((32, 64),)),
    "W3": (4096, 128, ((1, 8), (1, 64), (4, 8), (16, 32))),
    "W4": (4096, 128, ((32, 64),)),
    "W5": (1024, 512, ((8, 32), (8, 64))),
    "W6": (None, 512, ((8, 64), (8, 256))),
    "W7": (None, 512, ((32, 64), (32, 256))),
}
CASES = {f"{w}-c{c}-n{n}": (w, p, o, c, n) for w, (p, o, pairs) in GROUPS.items() for c, n in pairs}


def digest(v):
    return hashlib.sha256(json.dumps(v, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def arguments(key, url, model, arm, rep, out):
    w, length, cap, c, n = CASES[key]
    if length is not None:
        argv = [
            "--backend",
            "openai",
            "--base-url",
            url,
            "--endpoint",
            "/v1/completions",
            "--model",
            model,
            "--tokenizer",
            model,
            "--tokenizer-mode",
            "inkling",
            "--served-model-name",
            "inkling",
            "--seed",
            "0",
            "--temperature",
            "0",
            "--num-warmups",
            "8",
            "--max-concurrency",
            str(c),
            "--request-rate",
            "inf",
            "--num-prompts",
            str(n),
            "--save-result",
            "--save-detailed",
            "--dataset-name",
            "random",
            "--random-input-len",
            str(length),
            "--random-output-len",
            str(cap),
            "--random-range-ratio",
            "0",
            "--ignore-eos",
            "--result-dir",
            str(out),
            "--result-filename",
            "bench.json",
            "--percentile-metrics",
            "ttft,tpot,itl",
            "--metric-percentiles",
            "50,95,99",
        ]
    else:
        lines = subprocess.check_output(
            ["bash", str(DATA / "run-w67.sh"), w, str(n), arm, url, model],
            env=dict(os.environ, DRY_RUN="1"),
            text=True,
        ).splitlines()
        assert len(lines) == 3
        full = shlex.split(lines[rep])
        assert full[:3] == ["vllm", "bench", "serve"]
        argv = full[3:]
        argv[argv.index("--result-dir") + 1] = str(out)
        argv[argv.index("--result-filename") + 1] = "bench.json"
    argv[argv.index("--percentile-metrics") + 1] = "ttft,tpot,itl,e2el"
    return argv + ["--disable-tqdm"]


def parser():
    from vllm.benchmarks.serve import add_cli_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    p = FlexibleArgumentParser()
    add_cli_args(p)
    return p


def cli_audit(p, key, url, model, arm, rep, out):
    w, length, cap, c, n = CASES[key]
    line = arguments(key, url, model, arm, rep, out)
    args = p.parse_args(line)
    assert (
        args.seed == args.temperature == 0
        and args.num_warmups == 8
        and args.request_rate == float("inf")
    )
    assert args.max_concurrency == c and args.num_prompts == n and args.backend == "openai"
    assert (
        not args.profile
        and args.save_detailed
        and args.save_result
        and args.ignore_eos == (length is not None)
    )
    if length:
        assert args.random_input_len == length and args.random_output_len == cap
    else:
        assert args.no_oversample and args.sharegpt_output_len == cap
    return args, line


def freeze(model, write=False):
    import numpy as np
    from vllm.benchmarks.datasets import get_samples
    from vllm.tokenizers import get_tokenizer

    p = parser()
    tok = get_tokenizer(model, tokenizer_mode="inkling")
    w67 = json.loads((DATA / "replay.json").read_bytes())["prompts"]
    cases = {}
    bundles = {}
    for key, (w, length, cap, c, n) in CASES.items():
        args = None
        for arm in ("A", "F", "G2"):
            for rep in range(3):
                args, _ = cli_audit(p, key, "http://localhost:8020", model, arm, rep, "out")
        random.seed(0)
        np.random.seed(0)
        batch = get_samples(args, tok)
        assert len(batch) == n and all(x.expected_output_len == cap for x in batch)
        tokens = [
            tok(x.prompt, add_special_tokens=False).input_ids
            if isinstance(x.prompt, str)
            else x.prompt
            for x in batch
        ]
        if length is None:
            assert tokens == w67[:n], key
        assert all(len(ids) == (length or len(ids)) for ids in tokens), (
            key,
            [len(x) for x in tokens][:8],
        )
        v = dict(
            w=w,
            count=n,
            concurrency=c,
            sha256=digest(tokens),
            text_sha=digest([x.prompt for x in batch]),
            input_lens=list(map(len, tokens)),
            out_cap=cap,
            ignore_eos=args.ignore_eos,
        )
        print(key, v["sha256"][:12], sum(v["input_lens"]), flush=True)
        cases[key] = v
        bundles[key] = tokens
    fp = PLANS / "community-inputs.json"
    if write:
        fp.write_text(json.dumps(cases, indent=1))
    assert cases == json.loads(fp.read_text())
    assert len(cases) == 14
    b = PLANS / "community-ids.json"
    if not b.exists():
        b.write_text(json.dumps(bundles, separators=(",", ":")))
    assert json.loads(b.read_text()) == bundles
    print("Validated 126 command lines, 14 frozen input plans", flush=True)
    return cases


def run(folder, url, model, arm):
    import requests
    from vllm.benchmarks import serve

    p = parser()
    frozen = json.loads((PLANS / "community-inputs.json").read_text())
    for rep in range(3):
        for key, (w, length, cap, c, n) in CASES.items():
            d = folder / f"{key}-r{rep + 1}"
            if (d / "evidence.json").exists():
                assert (d / "bench.json").is_file()
                continue
            d.mkdir()
            args, argv = cli_audit(p, key, url, model, arm, rep, d)
            (d / "argv.json").write_text(json.dumps(["vllm", "bench", "serve", *argv]))
            # Materialize the actual prepared requests after tokenizer alignment, outside timing.
            orig = serve.benchmark

            async def checked(**kw):
                xs = kw["input_requests"]
                prompt = [x.prompt for x in xs]
                assert len(xs) == n and digest(prompt) == frozen[key]["text_sha"], key
                (d / "sample.json").write_text(
                    json.dumps(
                        dict(text_sha=digest(prompt), lengths=[x.prompt_len for x in xs], cap=cap)
                    )
                )
                return await orig(**kw)

            serve.benchmark = checked
            before = requests.get(url + "/metrics", timeout=20)
            before.raise_for_status()
            (d / "metrics-before.txt").write_text(
                "\n".join(
                    line
                    for line in before.text.splitlines()
                    if line.startswith("vllm:num_preemptions_total")
                )
            )
            begin = time.time_ns()
            try:
                v = serve.main(args)
            finally:
                serve.benchmark = orig
            end = time.time_ns()
            assert v["completed"] + v["failed"] == n
            invalid = [
                i
                for i, (nt, ni) in enumerate(zip(v["output_lens"], v["input_lens"]))
                if not (
                    0 < nt <= cap
                    and (length is None or nt == cap)
                    and ni == frozen[key]["input_lens"][i]
                )
            ]
            if invalid:
                print("LENGTH WARNING", key, invalid, flush=True)
            ev = dict(
                workload=key,
                arm=arm,
                rep=rep,
                input_sha=frozen[key]["sha256"],
                start_with_warmup=begin,
                end=end,
                failed=v["failed"],
                invalid=invalid,
                output_tps=v["output_throughput"],
                file_sha=hashlib.sha256((d / "bench.json").read_bytes()).hexdigest(),
            )
            (d / "evidence.json").write_text(json.dumps(ev))
            print(
                "BENCH",
                arm,
                key,
                rep,
                round(v["output_throughput"], 2),
                v["failed"],
                len(invalid),
                flush=True,
            )
            with (folder / "community.jsonl").open("a") as f:
                print(json.dumps(ev), file=f)
            response = requests.get(url + "/metrics", timeout=20)
            response.raise_for_status()
            (d / "metrics.txt").write_text(
                "\n".join(
                    line
                    for line in response.text.splitlines()
                    if line.startswith(
                        (
                            "vllm:num_preempt",
                            "vllm:num_requests_",
                            "vllm:kv_cache_usage_perc",
                            "vllm:request_queue_time_seconds_",
                        )
                    )
                )
            )


if __name__ == "__main__":
    if sys.argv[1] in ("--freeze", "--check"):
        freeze(sys.argv[2], sys.argv[1] == "--freeze")
    else:
        run(Path(sys.argv[1]), *sys.argv[2:])
