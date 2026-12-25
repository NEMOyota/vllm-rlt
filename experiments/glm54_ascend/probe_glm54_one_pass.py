"""Independent native 1-pass ablation. No scheduler option and no change to RLT defaults."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from benchmarks.chat_template import render_chat_prompt
from benchmarks.gsm8k import file_digest, score_thinking, select_doc_ids, thinking_close_id

from .native_smoke import CheckFailed, token_hash, token_ids

PROMPTS = ("What is 17 plus 34?", "简述水的三种常见物态。")


def shorten(model):
    """Called only on a disposable, warmed native worker before its first real request."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models.utils import extract_layer_index

    if len(model.damp_gates) != 2 or hasattr(model, "validate_rlt_runtime"):
        raise CheckFailed("expected_unmodified_two_pass_native")
    layout = model.loop_layout
    calls: Counter[str] = Counter()
    run_layers = model._run_layers
    # The native forward enumerates gates. Keep its exact residual, norm and
    # MRoPE logic. Jump to the real Coda slots without running the second gate.
    model.damp_gates = model.damp_gates[:1]
    registered = model.compilation_config.static_all_moe_layers
    coda_offset = sum(extract_layer_index(name) < layout.coda_start for name in registered)

    def run(pos, hidden, residual, start, end):
        if (start, end) == (0, layout.start):
            calls["prelude"] += 1
        elif (start, end) == (layout.start, layout.first_loop_end):
            calls["core0"] += 1
        elif (start, end) == (layout.coda_start, model.end_layer):
            calls["coda"] += 1
            ctx = get_forward_context()
            if ctx.all_moe_layers is not None:
                ctx.moe_layer_index = coda_offset
        else:
            raise CheckFailed("unexpected_one_pass_region")
        return run_layers(pos, hidden, residual, start, end)

    model._run_layers = run
    return calls


def generate(llm, prompt: list[int], count: int):
    from vllm import SamplingParams

    if not prompt or len(prompt) + count > 4096:
        raise CheckFailed("invalid_one_pass_context")
    (out,) = llm.generate(
        {"prompt_token_ids": prompt},
        SamplingParams(temperature=0, seed=0, max_tokens=count),
        use_tqdm=False,
    )
    (choice,) = out.outputs
    ids = token_ids(list(choice.token_ids))
    if (
        out.prompt_token_ids != prompt
        or not out.finished
        or choice.finish_reason not in ("stop", "length")
        or len(ids) > count
        or (choice.finish_reason == "length" and len(ids) != count)
    ):
        raise CheckFailed("invalid_one_pass_generation")
    return ids, choice.finish_reason


def agreement(target, predictions):
    if not predictions or len(target) != len(predictions):
        raise CheckFailed("missing_teacher_forced_predictions")
    mismatch = [i for i, (a, b) in enumerate(zip(target, predictions, strict=True)) if a != b]
    return dict(
        matches=len(target) - len(mismatch),
        positions=len(target),
        first_difference=mismatch[0] if mismatch else None,
        matching_prefix=mismatch[0] if mismatch else len(target),
    )


def gsm_cases(settings):
    if not settings["gsm_limit"]:
        return []
    path = Path(os.environ["GSM8K_JSONL"])
    if file_digest(path) != settings["gsm_sha256"]:
        raise CheckFailed("gsm_file_changed")
    docs = [json.loads(line) for line in path.read_text().splitlines()]
    if len(docs) != 1319 or any(
        not isinstance(doc, dict)
        or not isinstance(doc.get("question"), str)
        or not isinstance(doc.get("answer"), str)
        or "####" not in doc["answer"]
        for doc in docs
    ):
        raise CheckFailed("expected_complete_gsm8k_test_split")
    return [
        (i, docs[i])
        for i in select_doc_ids(len(docs), limit=settings["gsm_limit"], seed=0, split="test")
    ]


def measure(llm, run: Path, job: str, info: dict, settings: dict):
    short = job == "one_pass"
    path = run / "two_pass-quality.json"
    if short:
        reference = json.loads(path.read_text())
        if sorted(llm.collective_rpc("glm54_shorten", timeout=120)) != list(range(8)):
            raise CheckFailed("one_pass_missing_ranks")
    tokenizer = llm.get_tokenizer()
    results = []
    summary = info["quality"] = {"short_prompts": [], "gsm8k": "NOT_RUN"}
    cases = gsm_cases(settings)
    close = thinking_close_id(tokenizer) if cases else None
    counts: Counter[str] = Counter()
    for i, (index, doc) in enumerate([(None, dict(question=s)) for s in PROMPTS] + cases):
        prompt = render_chat_prompt(
            tokenizer,
            [{"role": "user", "content": doc["question"]}],
            enable_thinking=index is not None,
        )
        ids = token_ids(tokenizer.encode(prompt, add_special_tokens=False))
        if short and (reference[i]["id"] != index or reference[i]["prompt_ids"] != ids):
            raise CheckFailed("one_pass_prompt_changed")
        generated, stop = generate(llm, ids, 64 if index is None else 512)
        record = dict(
            id=index,
            prompt_ids=ids,
            token_ids=generated,
            finish=stop,
            text=tokenizer.decode(generated, skip_special_tokens=False),
        )
        results.append(record)
        if index is None:
            row = dict(tokens=len(generated), finish=stop, output_sha256=token_hash(generated))
            if short:
                target = reference[i]["token_ids"]
                # Every prediction starts from the same two-pass history, including
                # positions after the first disagreement. Never feed back draft IDs.
                predicted = [generate(llm, ids + target[:j], 1)[0][0] for j in range(len(target))]
                record["teacher_forced"] = predicted
                row["top1"] = agreement(target, predicted)
            summary["short_prompts"].append(row)
        else:
            score = score_thinking({"doc": doc}, generated, tokenizer, close)
            record["correct"] = score["correct"]
            counts["correct"] += int(score["correct"])
            counts["unparseable"] += int(score["unparseable"])
            counts["length_limited"] += int(stop == "length")
            if short:
                counts["wins"] += int(score["correct"] and not reference[i]["correct"])
                counts["losses"] += int(not score["correct"] and reference[i]["correct"])
    if cases:
        summary["gsm8k"] = dict(
            counts,
            total=len(cases),
            accuracy=counts["correct"] / len(cases),
            ids=[i for i, _ in cases],
        )
    (run / f"{job}-quality.json").write_text(json.dumps(results))
    if short:
        counts_by_rank = llm.collective_rpc("glm54_visits", timeout=120)
        if len(counts_by_rank) != 8 or any(
            set(row) != {"prelude", "core0", "coda"}
            or len(set(row.values())) != 1
            or row["core0"] < 1
            for row in counts_by_rank
        ):
            raise CheckFailed("one_pass_execution_unverified")
        summary["core0_calls_by_rank"] = [row["core0"] for row in counts_by_rank]
        observed = [row["top1"] for row in summary["short_prompts"]]
        summary["teacher_forced_top1"] = sum(row["matches"] for row in observed) / sum(
            row["positions"] for row in observed
        )
