"""Phase 1 functional checks. The offline engine is never exposed on a port."""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from .anchors import ANCHORS, require
from .measure import STAGES, Stopped, check_plugin, validate, write
from .plan import options

SIZES = (1, 2, 4)
KEYS = {f"{n}/{stage}" for n in SIZES for stage in STAGES}
ARM = "rlt_tp8"


def config():
    cfg = options(ARM)
    cfg.update(max_num_seqs=4, worker_extension_cls="experiments.glm54_w.anchors.FunctionalWorker")
    cfg["compilation_config"]["decode_cudagraph_capture_request_sizes"] = list(SIZES)
    return cfg


def compare(a, b):
    require(a and len(a) == len(b), "comparison_length")
    diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return dict(positions=len(a), matches=len(a) - len(diff), first_diff=diff[0] if diff else None)


def cases(tokenizer):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 17 plus 34? Reply with digits only."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="low",
    )
    p = list(tokenizer.encode(text, add_special_tokens=False))
    require(len(p) >= 2, "empty_prompt")
    batch = [p, p + p[:1], p + p[:2]]
    yield "prefill", [p], 1
    for i in range(3):
        yield f"graph{i}", [p], 16
    yield "pair", batch[:2], 4
    yield "padded", batch, 4
    ids = list(
        tokenizer.encode("Loop 计算与注意力。The next integer is 42. ", add_special_tokens=False)
    )
    require(ids, "empty_boundary")
    for n in (127, 128, 129, 2047, 2048, 2049):
        yield f"len{n}", [(ids * (n // len(ids) + 1))[:n]], 2
    yield "poison", batch, 4
    yield "eager", [p], 16


class Dispatch:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.schedule = scheduler.schedule
        self.peak = 0
        self.spans = defaultdict(list)
        self.replays = Counter()

    def __call__(self, *args, **kwargs):
        out = self.schedule(*args, **kwargs)
        if out.spans:
            self.peak = max(self.peak, len(self.scheduler._submissions_by_output_id))
            for s in out.spans:
                name = f"core{s.depth}" if out.op.value == "core" else out.op.value
                self.spans[s.request_id, s.token_start, s.token_count, s.prefill].append(name)
            if all(not s.prefill and s.token_count == 1 for s in out.spans):
                width = next(n for n in SIZES if n >= len(out.spans))
                self.replays[f"{width}/{name}"] += 1
        return out

    def verify(self, prompts, limit):
        totals = defaultdict(lambda: [0, 0])
        chunks = []
        for (rid, start, count, prefill), stages in self.spans.items():
            require(tuple(stages) == STAGES, f"incomplete_sequence_{start}_{stages}")
            totals[rid][0 if prefill else 1] += count
            if prefill:
                chunks.append(count)
        require(
            sorted(totals.values()) == sorted([len(p), limit - 1] for p in prompts), "wrong_rows"
        )
        if len(prompts) == 1 and len(prompts[0]) > 2048:
            require(len(chunks) > 1, "missing_chunked_prefill")
        return dict(inflight=self.peak, chunks=chunks, sequences=len(self.spans))


def drain(engine, initial):
    core = engine.engine_core.engine_core
    s = core.scheduler
    for _ in range(core.batch_queue_size + 2):
        if not core.batch_queue and not s.has_requests() and core.deferred_step is None:
            break
        require(not engine.step(), "unexpected_output")
    require(
        not engine.has_unfinished_requests()
        and not s.has_requests()
        and not core.batch_queue
        and core.deferred_step is None
        and not s._submissions_by_output_id
        and s.get_kv_cache_usage() == initial,
        "engine_or_kv_not_drained",
    )


def snapshot(llm, folder, label, **kwargs):
    rows = llm.collective_rpc("stage_snapshot", kwargs=kwargs, timeout=120)
    write(folder / f"{label}-ranks.json", rows)
    first = validate(rows, ARM, max_seqs=4)
    for r in rows:
        require(not (r["live"] or r["packed"] or r["states"]), f"rank{r['rank']}_leak")
        require(
            r["enabled"] != kwargs.get("eager", False) and set(r["counts"]) == KEYS,
            f"rank{r['rank']}_inventory",
        )
    return first, [r["peak_mib"] for r in sorted(rows, key=lambda r: r["rank"])]


def verify_replay(before, after, dispatch, prompts, limit, eager):
    delta = {k: after[k] - before[k] for k in KEYS if before[k] != after[k]}
    require(delta == ({} if eager else dispatch.replays), f"replay_delta_{delta}")
    width = next(n for n in SIZES if n >= len(prompts))
    for stage in STAGES:
        require(
            delta.get(f"{width}/{stage}", 0) == (0 if eager else limit - 1),
            f"missing_{width}_{stage}",
        )
    return delta


def measure(llm, folder, info, mark):
    from vllm import SamplingParams

    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    s = core.scheduler
    name = f"{type(s).__module__}.{type(s).__name__}"
    info.update(scheduler=name, queue_depth=core.batch_queue_size, cases={}, comparisons={})
    require(
        name == config()["scheduler_cls"] and core.async_scheduling and core.batch_queue_size >= 2,
        "not_async_loop_scheduler",
    )
    usage = s.get_kv_cache_usage()
    row, _ = snapshot(llm, folder, "initial", initial=True)
    require(
        row["state"] == "LoopGlmAscendModelState"
        and row["anchors"] == list(ANCHORS)
        and row["reorder"] == "PASS",
        "wrong_model_state",
    )
    counts = row.pop("counts")
    info.update(runtime=row, ranks=list(range(8)))
    outputs = {}
    for label, prompts, limit in cases(llm.get_tokenizer()):
        mark(label)
        eager = label == "eager"
        if label == "poison":
            require(
                sorted(llm.collective_rpc("start_poison", timeout=120)) == list(range(8)),
                "missing_poison_rank",
            )
        if eager:
            switched, _ = snapshot(llm, folder, "switch", eager=True)
            require(switched["counts"] == counts, "replay_during_switch")
        dispatch = Dispatch(s)
        with patch.object(s, "schedule", dispatch):
            results = llm.generate(
                [{"prompt_token_ids": p} for p in prompts],
                SamplingParams(temperature=0, seed=0, max_tokens=limit, ignore_eos=True),
                use_tqdm=False,
            )
            drain(engine, usage)
        batch = []
        for result, p in zip(results, prompts, strict=True):
            (out,) = result.outputs
            require(
                result.finished
                and list(result.prompt_token_ids) == p
                and len(out.token_ids) == limit,
                "incomplete_generation",
            )
            batch.append(list(out.token_ids))
        outputs[label] = batch
        write(folder / "outputs.json", outputs)
        row, peaks = snapshot(llm, folder, label, finish=label == "poison", eager=eager)
        info["peak_allocated_mib"] = peaks
        check = dispatch.verify(prompts, limit)
        check.update(
            tokens=limit,
            replays=verify_replay(counts, row["counts"], dispatch, prompts, limit, eager),
        )
        counts = row["counts"]
        info["cases"][label] = check
        if label == "prefill":
            info["prompt_sha256"] = hashlib.sha256(
                json.dumps(prompts[0], separators=(",", ":")).encode()
            ).hexdigest()
        elif label == "poison":
            live = sum(map(len, prompts)) + len(prompts) * (limit - 1)
            require(
                row["audit"]
                == dict(
                    saved=live,
                    restored=live,
                    pending=0,
                    decode=len(prompts) * (limit - 1),
                    padded=(4 - len(prompts)) * (limit - 1),
                ),
                "incomplete_poison",
            )
            info["poison"] = dict(**row["audit"], anchors=len(ANCHORS), ranks=8, mismatches=0)
            for i, seq in enumerate(batch):
                info["comparisons"][f"poison_vs_padded_{i}"] = compare(outputs["padded"][i], seq)
        elif not label.startswith("len"):
            ref = "prefill" if label == "graph0" else "graph0"
            ctrl = outputs[ref][0]
            n = min(len(ctrl), limit)
            info["comparisons"][f"{label}_vs_{ref}"] = compare(ctrl[:n], batch[0][:n])
    require(max(c["inflight"] for c in info["cases"].values()) >= 2, "no_async_overlap")
    info["structure"] = "PASS"
    drift = any(c["first_diff"] is not None for c in info["comparisons"].values())
    info["consistency"] = "REVIEW" if drift else "PASS"


def main():
    folder = Path(os.environ["W_RUN"])
    start = time.monotonic()
    info = dict(
        plan="functional", arm=ARM, status="RUNNING", structure="NOT_RUN", consistency="NOT_RUN"
    )

    def mark(phase):
        info.update(phase=phase, elapsed_s=round(time.monotonic() - start, 3))
        write(folder / "progress.json", info)
        print("PHASE", phase, flush=True)
        if phase not in ("done", "failed", "stopped") and (folder.parents[1] / "STOP").is_file():
            raise Stopped()

    try:
        mark("plugins")
        check_plugin(ARM)
        from vllm import LLM

        mark("load")
        llm = LLM(model=os.environ["MODEL_DIR"], **config())
        try:
            mark("inventory")
            measure(llm, folder, info, mark)
        finally:
            llm.llm_engine.engine_core.shutdown()
        info["status"] = info["consistency"]
        mark("done")
        return 0 if info["status"] == "PASS" else 2
    except Stopped:
        info["status"] = "STOPPED"
        mark("stopped")
        return 3
    except Exception as exc:
        traceback.print_exc()
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        info.update(
            status="FAIL",
            last_phase=info.get("phase"),
            error_type=type(exc).__name__,
            location=f"{Path(frame.filename).name}:{frame.lineno}",
        )
        if isinstance(exc, RuntimeError) and str(exc).startswith(
            ("rank", "missing_", "incomplete_", "replay_", "not_async_", "no_async_", "engine_or_")
        ):
            info["check"] = str(exc)[:180]
        mark("failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
