"""Tokenization and answer boundaries for the paired, offline depth probe."""

from __future__ import annotations

from dataclasses import dataclass

from benchmarks.chat_template import render_chat_prompt
from benchmarks.gsm8k import SCORER_THINKING, thinking_close_id

from .native_smoke import CheckFailed, token_ids

OPEN = "<think>"
CLOSE = "</think>"
ADDED_SCORER = "glm_added_final_v1"
TEXT_SCORER = "glm_text_final_v1"
# An always-thinking prompt needs room to finish reasoning before the answer.
THINKING_TOKENS = 512


@dataclass(frozen=True)
class Prompt:
    ids: list[int]
    limit: int
    opens_thinking: bool


def prepare_prompt(tokenizer, question, limit, *, gsm, low_effort, max_length) -> Prompt:
    rendered = render_chat_prompt(
        tokenizer,
        [{"role": "user", "content": question}],
        enable_thinking=gsm,
        reasoning_effort="low" if low_effort else None,
    )
    # GLM templates can ignore enable_thinking=False. Inspect the rendered
    # assistant turn instead of assuming the first generated token is an answer.
    opens = rendered.rfind(OPEN) > rendered.rfind(CLOSE)
    if opens:
        limit = max(limit, THINKING_TOKENS)
    # Keep the existing benchmark's exact encoding for its thinking_final_v1 recipe.
    ids = token_ids(
        tokenizer.encode(rendered)
        if gsm and not low_effort
        else tokenizer.encode(rendered, add_special_tokens=False)
    )
    if len(ids) + limit > max_length:
        raise CheckFailed("invalid_one_pass_context")
    return Prompt(ids, limit, opens)


@dataclass(frozen=True)
class Boundary:
    kind: str
    ids: tuple[int, ...] = ()

    @property
    def scorer(self) -> str:
        if self.kind == "special":
            return SCORER_THINKING
        if self.kind == "added":
            return ADDED_SCORER
        if self.kind == "split":
            return TEXT_SCORER
        return "NOT_RUN"

    @property
    def low_effort(self) -> bool:
        return self.kind in ("added", "split")


def detect_boundary(tokenizer, *, exploratory: bool) -> Boundary:
    """Keep the benchmark strict. Accept a verified GLM marker only in exploration."""
    try:
        return Boundary("special", (thinking_close_id(tokenizer),))
    except ValueError:
        if not exploratory:
            raise CheckFailed("gsm_requires_special_think_close") from None

    # convert_tokens_to_ids may return UNK for a multi-token string. Check
    # the actual encoder and decoder without allocating new vocabulary entries.
    ids = tokenizer.encode(CLOSE, add_special_tokens=False)
    forbidden = {
        getattr(tokenizer, name, None)
        for name in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    }
    if not ids or any(type(i) is not int or i < 0 or i in forbidden for i in ids):
        return Boundary("invalid_or_reserved")
    if tokenizer.decode(ids, skip_special_tokens=False) != CLOSE:
        return Boundary("no_roundtrip")
    if len(ids) > 1:
        return Boundary("split", tuple(ids))

    # Some GLM checkpoints register </think> as an ordinary AddedToken.
    # Require the exact entry and both mappings, without changing special IDs.
    (token_id,) = ids
    entry = getattr(tokenizer, "added_tokens_decoder", {}).get(token_id)
    mapped = tokenizer.convert_tokens_to_ids(CLOSE)
    if (
        getattr(entry, "special", None) is not False
        or getattr(entry, "content", None) != CLOSE
        or type(mapped) is not int
        or mapped != token_id
        or tokenizer.convert_ids_to_tokens(token_id) != CLOSE
    ):
        return Boundary("unverified_added_token")
    return Boundary("added", (token_id,))


def final_answer(
    tokenizer, ids: list[int], *, needs_close: bool, boundary: Boundary | None = None
) -> tuple[str, bool]:
    """Return an answer and whether a required close was missing. Never score reasoning."""
    if boundary is not None and boundary.kind in ("special", "added"):
        # A sequence of unrelated IDs may also decode to the marker text.
        # Find the last actual marker before decoding any answer tokens.
        (close_id,) = boundary.ids
        positions = [i for i, token in enumerate(ids) if token == close_id]
        if needs_close and not positions:
            return "", True
        suffix_ids = ids[positions[-1] + 1 :] if positions else ids
        if not suffix_ids:
            return "", False
        raw = tokenizer.decode(suffix_ids, skip_special_tokens=False)
        if OPEN in raw or CLOSE in raw:
            return "", True
        return tokenizer.decode(suffix_ids, skip_special_tokens=True).strip(), False

    # Keep the marker even when the tokenizer strips it as a special token.
    # Split after decoding so adjacent whitespace and BPE merges are harmless.
    stop = {getattr(tokenizer, key, None) for key in ("eos_token_id", "pad_token_id")}
    end = len(ids)
    while end and ids[end - 1] in stop:
        end -= 1
    if not end:
        return "", needs_close
    raw = tokenizer.decode(ids[:end], skip_special_tokens=False)
    _, closing, suffix = raw.rpartition(CLOSE)
    if OPEN in suffix or (needs_close and not closing):
        return "", True
    if closing:
        return suffix.strip(), False
    return tokenizer.decode(ids, skip_special_tokens=True), False
