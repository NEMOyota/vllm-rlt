"""Independent native 1-pass ablation. No scheduler option and no change to RLT defaults."""

from __future__ import annotations

import json
import os
import unicodedata
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.gsm8k import (
    digest,
    file_digest,
    score_thinking,
    score_thinking_final,
    select_doc_ids,
)

from .native_smoke import CheckFailed, token_hash, token_ids
from .one_pass_progress import DepthProgress, atomic_json
from .one_pass_tokenizer import (
    THINKING_TOKENS,
    Boundary,
    Prompt,
    detect_boundary,
    final_answer,
    prepare_prompt,
)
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
GSM_TOKENS = THINKING_TOKENS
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


@dataclass(frozen=True)
class Inputs:
    smoke: list[int]
    short: list[Prompt]
    math: list[tuple[int, dict, Prompt]]
    boundary: Boundary
    evidence: dict


def prepare_math(
    tokenizer, cases, explore, max_length
) -> tuple[Boundary, list[tuple[int, dict, Prompt]]]:
    if not cases and not explore:
        return Boundary("disabled"), []
    try:
        boundary = detect_boundary(tokenizer, exploratory=explore)
        if boundary.scorer == "NOT_RUN":
            return boundary, []
        requests = []
        for index, doc in cases:
            prompt = prepare_prompt(
                tokenizer,
                doc["question"],
                GSM_TOKENS,
                gsm=True,
                low_effort=boundary.low_effort,
                max_length=max_length,
            )
            requests.append((index, doc, prompt))
        return boundary, requests
    except (ValueError, CheckFailed) as exc:
        # Only optional prompt preparation may degrade. Dataset validation,
        # generation, scoring and worker errors must remain fatal.
        if not explore:
            raise
        return Boundary(str(exc) if isinstance(exc, CheckFailed) else "gsm_tokenization_failed"), []


def prepare_inputs(tokenizer, settings: dict, max_length: int) -> Inputs:
    """Exercise the actual tokenizer before either expensive model load."""
    explore = settings.get("exploratory", False)
    smoke = token_ids(tokenizer.encode("1, 2, 3,", add_special_tokens=False))
    if len(smoke) + SMOKE_TOKENS > max_length:
        raise CheckFailed("invalid_one_pass_context")
    short = [
        prepare_prompt(
            tokenizer,
            case.question,
            ANSWER_TOKENS if case.answer is not None else OPEN_TOKENS,
            gsm=False,
            low_effort=explore,
            max_length=max_length,
        )
        for case in PROMPTS
    ]
    cases = gsm_cases(settings)
    boundary, math = prepare_math(tokenizer, cases, explore, max_length)
    evidence = dict(
        boundary=boundary.kind,
        close_tokens=len(boundary.ids),
        gsm_scorer=boundary.scorer if math else "NOT_RUN",
        gsm_requested=len(cases),
        gsm_prepared=len(math),
        short_opens_thinking=sum(p.opens_thinking for p in short),
        gsm_opens_thinking=sum(p.opens_thinking for _, _, p in math),
        short_effort="low" if explore else "default",
        gsm_effort="low" if boundary.low_effort else "default",
        inputs_sha256=digest(
            [
                smoke,
                boundary.ids,
                [(p.ids, p.limit, p.opens_thinking) for p in short],
                [(index, p.ids, p.limit, p.opens_thinking) for index, _, p in math],
            ]
        ),
    )
    return Inputs(smoke, short, math, boundary, evidence)


def preflight(run: Path, job: str, settings: dict, max_length: int) -> dict:
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(os.environ["MODEL_DIR"], local_files_only=True)
    evidence = prepare_inputs(tokenizer, settings, max_length).evidence
    if settings.get("diagnostic") and evidence["inputs_sha256"] != settings["expected_inputs"]:
        raise CheckFailed("diagnostic_inputs_changed")
    if job == "one_pass":
        reference = json.loads((run / "two_pass.json").read_bytes())
        if reference.get("tokenizer") != evidence:
            raise CheckFailed("depth_tokenizer_changed")
        if reference.get("quality", {}).get("complete") is not True:
            raise CheckFailed("incomplete_two_pass_reference")
    return evidence


def collect(
    llm, run: Path, job: str, summary: dict, inputs: Inputs, progress: DepthProgress
) -> None:
    progress.start("prepare_cases")
    tokenizer = llm.get_tokenizer()
    path = run / f"{job}-quality.json"
    reference = None
    if job == "one_pass":
        reference = json.loads((run / "two_pass-quality.json").read_bytes())
        if len(reference) != len(PROMPTS) + len(inputs.math):
            raise CheckFailed("incomplete_two_pass_reference")
        for previous in reference[: len(PROMPTS)]:
            if len(token_ids(previous["token_ids"])) != len(previous.get("teacher_forced", [])):
                raise CheckFailed("missing_teacher_forced_predictions")
    progress.record("done")

    progress.start(
        "smoke", case="prefill_decode", prompt_tokens=len(inputs.smoke), limit=SMOKE_TOKENS
    )
    smoke, _ = generate(llm, inputs.smoke, SMOKE_TOKENS, ignore_eos=True)
    summary["prefill_decode"] = dict(tokens=len(smoke), output_sha256=token_hash(smoke))
    progress.record("done", tokens=len(smoke))
    results: list[dict] = []

    def complete(stage: str, name: str, prompt: Prompt):
        ids = prompt.ids
        progress.start(stage, case=name, prompt_tokens=len(ids), limit=prompt.limit)
        previous = reference[len(results)] if reference is not None else None
        if previous is not None and (previous["id"] != name or previous["prompt_ids"] != ids):
            raise CheckFailed("one_pass_prompt_changed")
        generated, stop = generate(llm, ids, prompt.limit)
        record = dict(
            id=name,
            prompt_ids=ids,
            token_ids=generated,
            finish=stop,
        )
        results.append(record)
        # Save the validated output even if decoding or scoring it later fails.
        atomic_json(path, results)
        progress.record("generated", tokens=len(generated), finish=stop)
        return record, previous

    exact: Counter[str] = Counter()
    exact_total = sum(case.answer is not None for case in PROMPTS)
    rows: list[dict] = []
    summary.update(short_prompts=rows, gsm8k="NOT_RUN", gsm_completed=0)
    for case, prompt in zip(PROMPTS, inputs.short, strict=True):
        record, previous = complete("short", case.name, prompt)
        generated = record["token_ids"]
        record["text"], missing = final_answer(
            tokenizer, generated, needs_close=prompt.opens_thinking, boundary=inputs.boundary
        )
        row: dict[str, Any] = dict(
            id=case.name,
            tokens=len(generated),
            limit=prompt.limit,
            missing_close=missing,
            finish=record["finish"],
            nonempty=bool(record["text"].strip()),
            unique_tokens=len(set(generated)),
            output_sha256=token_hash(generated),
        )
        if case.answer is not None:
            correct = normalize(record["text"]) == normalize(case.answer)
            record["correct"] = row["correct"] = correct
            add_score(exact, correct, previous)
            if exact["total"] == exact_total:
                summary["exact"] = score_summary(exact)
        rows.append(row)
        atomic_json(path, results)
        progress.record("scored", missing_close=missing)
        # Both engines replay every prefix of the two-pass generation. Compare
        # the reference against itself too: fresh prefill can differ from decode.
        target = token_ids(previous["token_ids"]) if previous is not None else generated
        ids = record["prompt_ids"]
        progress.start("replay", case=case.name, positions=len(target), completed=0)
        predicted = []
        for j in range(len(target)):
            predicted.append(generate(llm, ids + target[:j], 1)[0][0])
            progress.record("prefix", completed=len(predicted))
        record["teacher_forced"] = predicted
        row["top1"] = agreement(target, predicted)
        if previous is not None:
            row["same_generation"] = generated == target
            row["replay_matches"] = agreement(token_ids(previous["teacher_forced"]), predicted)[
                "matches"
            ]
        atomic_json(path, results)
        progress.record("done", matches=row["top1"]["matches"])
    matches = sum(row["top1"]["matches"] for row in rows)
    positions = sum(row["top1"]["positions"] for row in rows)
    summary.update(teacher_forced_top1=matches / positions, matches=matches, positions=positions)
    if reference is not None:
        summary["replay_top1"] = sum(row["replay_matches"] for row in rows) / positions

    gsm: Counter[str] = Counter()
    for index, doc, prompt in inputs.math:
        summary["gsm8k"] = "IN_PROGRESS"
        record, previous = complete("gsm8k", f"gsm8k_{index}", prompt)
        if inputs.boundary.kind != "special":
            final, missing = final_answer(
                tokenizer, record["token_ids"], needs_close=True, boundary=inputs.boundary
            )
            score = score_thinking_final({"doc": doc}, None if missing else final)
        else:
            score = score_thinking(
                {"doc": doc}, record["token_ids"], tokenizer, inputs.boundary.ids[0]
            )
            missing = not score["has_closing"]
            final = score.get("final_text", "")
        record["text"] = final
        record["correct"] = score["correct"]
        add_score(gsm, score["correct"], previous)
        gsm["missing_close"] += int(missing)
        gsm["unparseable"] += int(score["unparseable"])
        gsm["length_limited"] += int(record["finish"] == "length")
        summary["gsm_completed"] = gsm["total"]
        atomic_json(path, results)
        progress.record("scored", missing_close=missing)
    if gsm:
        summary["gsm8k"] = dict(
            score_summary(gsm), ids=[i for i, _, _ in inputs.math], scorer=inputs.boundary.scorer
        )
    elif inputs.evidence["gsm_requested"]:
        summary["gsm8k_reason"] = inputs.boundary.kind
    summary["sampled_tokens"] = len(smoke) + positions + sum(len(r["token_ids"]) for r in results)


def engine_inputs(llm, info: dict, settings: dict, progress: DepthProgress) -> Inputs:
    progress.start("engine_tokenizer")
    inputs = prepare_inputs(
        llm.get_tokenizer(), settings, llm.llm_engine.model_config.max_model_len
    )
    if info.setdefault("tokenizer", inputs.evidence) != inputs.evidence:
        raise CheckFailed("engine_tokenizer_mismatch")
    progress.record("done")
    return inputs


@contextmanager
def traced_depth(llm, passes: int, progress: DepthProgress, summary: dict):
    """Install a single worker trace and validate it against the enclosed samples."""
    progress.start("depth_begin")
    ranks = llm.collective_rpc("glm54_depth_begin", args=(passes,), timeout=INVENTORY_TIMEOUT_S)
    try:
        check_ranks(ranks)
        progress.record("done")
        yield
        progress.start("depth_end")
    except Exception as exc:
        # Preserve the generation failure even when the trace is incomplete.
        # m1_job also shuts the entire engine down in its finally block.
        with suppress(OSError):
            progress.record("error", exception=type(exc).__name__)
        with suppress(Exception):
            llm.collective_rpc("glm54_depth_end", timeout=INVENTORY_TIMEOUT_S)
        raise
    traces = llm.collective_rpc("glm54_depth_end", timeout=INVENTORY_TIMEOUT_S)
    progress.record("received")
    summary["execution"] = execution(traces, passes, sampled_tokens=summary["sampled_tokens"])


def measure(llm, run: Path, job: str, info: dict, settings: dict):
    passes = {"two_pass": 2, "one_pass": 1}[job]
    progress = DepthProgress(run, job, info)
    inputs = engine_inputs(llm, info, settings, progress)
    summary: dict[str, Any] = {"complete": False}
    info["quality"] = summary
    with traced_depth(llm, passes, progress, summary), progress.observe(llm):
        collect(llm, run, job, summary, inputs, progress)
    summary["complete"] = True
    progress.record("done")
