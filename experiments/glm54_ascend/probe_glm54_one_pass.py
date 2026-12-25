"""Independent native 1-pass ablation. No scheduler option and no change to RLT defaults."""

from __future__ import annotations

import json
import os
import unicodedata
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.chat_template import render_chat_prompt
from benchmarks.gsm8k import file_digest, score_thinking, select_doc_ids, thinking_close_id

from .native_smoke import CheckFailed, token_hash, token_ids
from .one_pass_trace import check_ranks, execution
from .worker_probe import INVENTORY_TIMEOUT_S


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    answer: str | None = None


# Keep named answers independent of the two-pass model's own answer. Free
# responses are for local review; a non-empty completion is not a quality score.
PROMPTS = (
    Case("arithmetic_en", "What is 17 plus 34? Reply with digits only.", "51"),
    Case("extraction_zh", "订单代码是 K72，数量为 9。只输出订单代码。", "K72"),
    Case(
        "ordering_en",
        "Ada is taller than Ben. Ben is taller than Tom. Who is shortest? Reply with a name only.",
        "Tom",
    ),
    Case("arithmetic_zh", "一盒有 6 支笔，4 盒共有几支？只输出阿拉伯数字。", "24"),
    Case("explain_zh", "简述水的三种常见物态。"),
    Case("explain_en", "In one sentence, explain why the Moon shines at night."),
)
ANSWER_TOKENS = 16
OPEN_TOKENS = 64
GSM_TOKENS = 512
GSM_TEST_SIZE = 1319
GSM_SAMPLE = Path(__file__).with_name("fixtures") / "gsm8k-8.jsonl"
GSM_SAMPLE_SIZE = 8
# First token samples the prompt, the second requires a decode step. This
# diagnostic never contributes to quality, including for an immediate EOS.
SMOKE_TOKENS = 2


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip().rstrip(".。!?").rstrip()


def generate(llm, prompt: list[int], count: int, *, ignore_eos: bool = False):
    from vllm import SamplingParams

    if not prompt or len(prompt) + count > llm.llm_engine.model_config.max_model_len:
        raise CheckFailed("invalid_one_pass_context")
    (out,) = llm.generate(
        {"prompt_token_ids": prompt},
        SamplingParams(temperature=0, seed=0, max_tokens=count, ignore_eos=ignore_eos),
        use_tqdm=False,
    )
    (choice,) = out.outputs
    ids = token_ids(list(choice.token_ids))
    if (
        out.prompt_token_ids != prompt
        or not out.finished
        or choice.finish_reason not in ("stop", "length")
        or (ignore_eos and choice.finish_reason != "length")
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
    sample = settings.get("gsm_sample", False)
    path = GSM_SAMPLE if sample else Path(os.environ["GSM8K_JSONL"])
    if file_digest(path) != settings["gsm_sha256"]:
        raise CheckFailed("gsm_file_changed")
    docs = [json.loads(line) for line in path.read_text().splitlines()]
    if len(docs) != (GSM_SAMPLE_SIZE if sample else GSM_TEST_SIZE) or any(
        not isinstance(doc, dict)
        or not isinstance(doc.get("question"), str)
        or not isinstance(doc.get("answer"), str)
        or "####" not in doc["answer"]
        for doc in docs
    ):
        raise CheckFailed("invalid_gsm8k_input")
    ids = select_doc_ids(GSM_TEST_SIZE, limit=settings["gsm_limit"], seed=0, split="test")
    if sample:
        if [doc.get("id") for doc in docs] != ids:
            raise CheckFailed("gsm_sample_id_mismatch")
        return list(zip(ids, docs, strict=True))
    return [(i, docs[i]) for i in ids]


def add_score(counts: Counter[str], correct: bool, previous: dict | None) -> None:
    counts["total"] += 1
    counts["correct"] += int(correct)
    if previous is not None:
        other = previous["correct"]
        counts["wins"] += int(correct and not other)
        counts["losses"] += int(not correct and other)
        counts["both_correct"] += int(correct and other)
        counts["both_wrong"] += int(not correct and not other)


def score_summary(counts: Counter[str]) -> dict:
    return dict(counts, accuracy=counts["correct"] / counts["total"])


def collect(llm, run: Path, job: str, summary: dict, settings: dict) -> None:
    tokenizer = llm.get_tokenizer()
    cases = gsm_cases(settings)
    close = thinking_close_id(tokenizer) if cases else None
    reference = None
    if job == "one_pass":
        reference = json.loads((run / "two_pass-quality.json").read_bytes())
        if len(reference) != len(PROMPTS) + len(cases):
            raise CheckFailed("incomplete_two_pass_reference")

    smoke_ids = token_ids(tokenizer.encode("1, 2, 3,", add_special_tokens=False))
    smoke, _ = generate(llm, smoke_ids, SMOKE_TOKENS, ignore_eos=True)
    summary["prefill_decode"] = dict(tokens=len(smoke), output_sha256=token_hash(smoke))
    results: list[dict] = []

    def complete(name: str, question: str, limit: int, *, thinking: bool):
        prompt = render_chat_prompt(
            tokenizer, [{"role": "user", "content": question}], enable_thinking=thinking
        )
        # Match benchmarks.gsm8k's thinking_final_v1 tokenization exactly.
        ids = token_ids(
            tokenizer.encode(prompt)
            if thinking
            else tokenizer.encode(prompt, add_special_tokens=False)
        )
        previous = reference[len(results)] if reference is not None else None
        if previous is not None and (previous["id"] != name or previous["prompt_ids"] != ids):
            raise CheckFailed("one_pass_prompt_changed")
        generated, stop = generate(llm, ids, limit)
        record = dict(
            id=name,
            prompt_ids=ids,
            token_ids=generated,
            finish=stop,
            text=tokenizer.decode(generated, skip_special_tokens=True),
        )
        results.append(record)
        return record, previous

    exact: Counter[str] = Counter()
    rows: list[dict] = []
    summary.update(short_prompts=rows, gsm8k="NOT_RUN")
    for case in PROMPTS:
        limit = ANSWER_TOKENS if case.answer is not None else OPEN_TOKENS
        record, previous = complete(case.name, case.question, limit, thinking=False)
        generated = record["token_ids"]
        row: dict[str, Any] = dict(
            id=case.name,
            tokens=len(generated),
            finish=record["finish"],
            nonempty=bool(record["text"].strip()),
            unique_tokens=len(set(generated)),
            output_sha256=token_hash(generated),
        )
        if case.answer is not None:
            correct = normalize(record["text"]) == normalize(case.answer)
            record["correct"] = row["correct"] = correct
            add_score(exact, correct, previous)
        # Both engines replay every prefix of the two-pass generation. Compare
        # the reference against itself too: fresh prefill can differ from decode.
        target = token_ids(previous["token_ids"]) if previous is not None else generated
        ids = record["prompt_ids"]
        predicted = [generate(llm, ids + target[:j], 1)[0][0] for j in range(len(target))]
        record["teacher_forced"] = predicted
        row["top1"] = agreement(target, predicted)
        if previous is not None:
            row["same_generation"] = generated == target
            row["replay_matches"] = agreement(token_ids(previous["teacher_forced"]), predicted)[
                "matches"
            ]
        rows.append(row)
    if exact:
        summary["exact"] = score_summary(exact)
    matches = sum(row["top1"]["matches"] for row in rows)
    positions = sum(row["top1"]["positions"] for row in rows)
    summary.update(teacher_forced_top1=matches / positions, matches=matches, positions=positions)
    if reference is not None:
        summary["replay_top1"] = sum(row["replay_matches"] for row in rows) / positions

    gsm: Counter[str] = Counter()
    for index, doc in cases:
        record, previous = complete(f"gsm8k_{index}", doc["question"], GSM_TOKENS, thinking=True)
        score = score_thinking({"doc": doc}, record["token_ids"], tokenizer, close)
        record["correct"] = score["correct"]
        add_score(gsm, score["correct"], previous)
        gsm["unparseable"] += int(score["unparseable"])
        gsm["length_limited"] += int(record["finish"] == "length")
    if gsm:
        summary["gsm8k"] = dict(score_summary(gsm), ids=[i for i, _ in cases])
    summary["sampled_tokens"] = len(smoke) + positions + sum(len(r["token_ids"]) for r in results)
    (run / f"{job}-quality.json").write_text(json.dumps(results, ensure_ascii=False))


def measure(llm, run: Path, job: str, info: dict, settings: dict):
    passes = {"two_pass": 2, "one_pass": 1}[job]
    summary: dict[str, Any] = {}
    info["quality"] = summary
    ranks = llm.collective_rpc("glm54_depth_begin", args=(passes,), timeout=INVENTORY_TIMEOUT_S)
    try:
        check_ranks(ranks)
        collect(llm, run, job, summary, settings)
    except Exception:
        # Preserve the generation failure even when the trace is incomplete.
        # m1_job also shuts the entire engine down in its finally block.
        with suppress(Exception):
            llm.collective_rpc("glm54_depth_end", timeout=INVENTORY_TIMEOUT_S)
        raise
    traces = llm.collective_rpc("glm54_depth_end", timeout=INVENTORY_TIMEOUT_S)
    summary["execution"] = execution(traces, passes, sampled_tokens=summary["sampled_tokens"])
