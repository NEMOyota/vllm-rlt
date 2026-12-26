"""CPU contracts for the isolated GLM-5.4 gated-depth probe."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from benchmarks.gsm8k import SCORER_THINKING, thinking_close_id
from experiments.glm54_ascend import probe_glm54_one_pass as probe
from experiments.glm54_ascend.native_smoke import CheckFailed
from experiments.glm54_ascend.one_pass_tokenizer import (
    ADDED_SCORER,
    CLOSE,
    TEXT_SCORER,
    detect_boundary,
    final_answer,
)
from experiments.glm54_ascend.one_pass_trace import DepthProbe, execution, route
from experiments.glm54_ascend.stage_probe import WorkerProbe
from experiments.glm54_ascend.worker_probe import INVENTORY_TIMEOUT_S, RANKS


class Gate(nn.Module):
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def forward(self, inputs, candidate):
        return inputs + self.beta * (candidate - inputs)


class Processor(nn.Module):
    def forward(self, head, hidden):
        return head(hidden)


class Native(nn.Module):
    """Keep the expanded Coda position fixed when skipping the second Core."""

    def __init__(self, start, width, tail):
        super().__init__()
        end = start + width
        coda = end + width
        self.end_layer = coda + tail
        self.loop_layout = NS(
            start=start,
            first_loop_end=end,
            loop_layers=width,
            coda_start=coda,
            effective_layers=self.end_layer,
            cycles=2,
        )
        self.vllm_config = NS(model_config=NS(enforce_eager=True))
        self.compilation_config = NS(
            static_all_moe_layers=[f"model.layers.{i}.mlp" for i in (start - 1, start, start, coda)]
        )
        self.damp_gates = nn.ModuleList([Gate(0.25), Gate(0.75)])
        self.norm = nn.RMSNorm(2, elementwise_affine=False)
        self.vocab_size = 3
        self.attention_impls = [NS(position_rope=None)]

    def _run_layers(self, pos, hidden, residual, start, end):
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        if ctx.all_moe_layers is not None:
            slot = self.loop_layout.start if start == self.loop_layout.first_loop_end else start
            if slot == 0:
                slot = self.loop_layout.start - 1
            assert ctx.all_moe_layers[ctx.moe_layer_index] == f"model.layers.{slot}.mlp"
            ctx.moe_layer_index += 1
        if start == 0:
            return hidden + 1
        if start == self.loop_layout.coda_start:
            return hidden * 2 + 3
        return hidden + torch.tensor([4, -8])

    def forward(self, x, *, raw=False):
        layout = self.loop_layout
        h = self._run_layers(None, x, None, 0, layout.start)
        for i, gate in enumerate(self.damp_gates):
            start = layout.start + i * layout.loop_layers
            candidate = self._run_layers(None, h.clone(), None, start, start + layout.loop_layers)
            h = gate(h, candidate)
        h = self._run_layers(None, candidate if raw else h, None, layout.coda_start, self.end_layer)
        return self.norm(h)


def native(shape=(2, 3, 1)):
    head = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1, 0], [0, 1], [1, -1]]))
    return NS(model=Native(*shape), lm_head=head, logits_processor=Processor())


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("shape", [(2, 3, 1), (26, 28, 24)])
def test_gated_coda_logits_and_default_restoration(passes, shape):
    from vllm.forward_context import override_forward_context

    lm = native(shape)
    model = lm.model
    original = model.damp_gates
    worker = NS(rank=3, model_runner=NS(get_model=lambda: NS(language_model=lm)))
    assert WorkerProbe.glm54_depth_begin(worker, passes) == 3
    with pytest.raises(RuntimeError, match="already active"):
        WorkerProbe.glm54_depth_begin(worker, passes)
    for rows in (4, 1):
        x = torch.arange(rows * 2, dtype=torch.float).reshape(rows, 2)
        ctx = NS(all_moe_layers=model.compilation_config.static_all_moe_layers, moe_layer_index=0)
        with override_forward_context(ctx):
            logits = lm.logits_processor(lm.lm_head, model(x))
        assert ctx.moe_layer_index == len(ctx.all_moe_layers)
        # Compute the expected logits independently of forward, gates and head.
        gated = x + 1 + (torch.tensor([1, -2]) if passes == 1 else torch.tensor([4, -8]))
        norm = torch.nn.functional.rms_norm(gated * 2 + 3, (2,))
        a, b = norm.unbind(-1)
        torch.testing.assert_close(logits, torch.stack([a, b, a - b], -1))
    trace = WorkerProbe.glm54_depth_end(worker)
    assert trace["rank"] == 3 and trace["coda_moe_offset"] == 3 and trace["logit_rows"] == 5
    assert trace["calls"] == dict.fromkeys((*route(passes), "lm_head"), 2)
    assert model.damp_gates is original and "_run_layers" not in vars(model)
    assert not any(module._forward_hooks for module in (*original, model.norm, lm.logits_processor))
    with override_forward_context(NS(all_moe_layers=None, moe_layer_index=0)):
        restored = model(x)
    torch.testing.assert_close(
        restored, torch.nn.functional.rms_norm((x + 1 + torch.tensor([4, -8])) * 2 + 3, (2,))
    )


@pytest.mark.parametrize("bad", ["raw", "head", "shape", "second", "rope"])
def test_rejects_incorrect_execution_and_removes_hooks(bad):
    from vllm.forward_context import override_forward_context

    lm = native()
    original = lm.model.damp_gates
    probe_depth = DepthProbe(lm, 1)
    with override_forward_context(NS(all_moe_layers=None, moe_layer_index=0)):
        x = torch.ones(2, 2)
        if bad == "raw":
            with pytest.raises(CheckFailed, match="coda_did_not_receive"):
                lm.model(x, raw=True)
        elif bad == "second":
            with pytest.raises(CheckFailed, match="unexpected_depth_event_gate1"):
                original[1](x, x)
        else:
            h = lm.model(x)
            if bad == "head":
                with pytest.raises(CheckFailed, match="unexpected_native_lm_head"):
                    lm.logits_processor(nn.Identity(), h)
            elif bad == "shape":
                lm.model.vocab_size += 1
                with pytest.raises(CheckFailed, match="logit_shape"):
                    lm.logits_processor(lm.lm_head, h)
            else:
                lm.logits_processor(lm.lm_head, h)
                lm.model.attention_impls[0].position_rope = x
    with pytest.raises(CheckFailed, match="incomplete_depth_trace|rope_not_cleared"):
        probe_depth.close()
    assert lm.model.damp_gates is original
    assert not lm.model.norm._forward_hooks


@pytest.mark.parametrize("bad", ["rlt", "graph", "layout", "experts", "gate", "depth"])
def test_invalid_native_config_is_never_modified(bad):
    lm = native()
    model = lm.model
    orig = model.damp_gates
    if bad == "rlt":
        model.validate_rlt_runtime = lambda: None
    elif bad == "graph":
        model.vllm_config.model_config.enforce_eager = False
    elif bad == "layout":
        model.loop_layout.coda_start -= 1
    elif bad == "experts":
        model.compilation_config.static_all_moe_layers.pop(2)
    elif bad == "gate":
        orig.append(Gate(0.5))
    with pytest.raises(CheckFailed):
        DepthProbe(lm, 3 if bad == "depth" else 1)
    assert orig is model.damp_gates and not orig[0]._forward_hooks


def traces(passes, tokens=5):
    return [
        dict(
            rank=rank,
            calls=dict.fromkeys((*route(passes), "lm_head"), tokens),
            coda_moe_offset=79,
            logit_rows=tokens if rank == 0 else 0,
        )
        for rank in reversed(RANKS)
    ]


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "bool", "gate", "extra", "zero", "offset", "logits", "drift"]
)
def test_every_rank_must_attest_to_same_depth(bad):
    rows = traces(1)
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1]["rank"] = 1
    elif bad == "bool":
        rows[-1]["rank"] = False
    elif bad == "gate":
        del rows[0]["calls"]["gate0"]
    elif bad == "extra":
        rows[0]["calls"]["gate1"] = 1
    elif bad == "zero":
        rows[0]["calls"]["lm_head"] = 0
    elif bad == "offset":
        rows[0]["coda_moe_offset"] -= 1
    elif bad == "logits":
        rows[-1]["logit_rows"] = 0
    elif bad == "drift":
        rows[0]["calls"] = dict.fromkeys(rows[0]["calls"], 4)
    with pytest.raises(CheckFailed):
        execution(rows, 1, sampled_tokens=5)


class Offline:
    """A native RPC double with distinct free-run and prefix replay results."""

    def __init__(self):
        self.depth = None
        self.inputs = []
        self.prompt = [1]
        self.llm_engine = NS(model_config=NS(max_model_len=4096))

    def collective_rpc(self, name, timeout, args=()):
        assert timeout == INVENTORY_TIMEOUT_S
        if name == "glm54_depth_begin":
            assert self.depth is None
            (self.depth,) = args
            self.tokens = 0
            return RANKS
        assert name == "glm54_depth_end"
        rows = traces(self.depth, self.tokens)
        self.depth = None
        return rows

    def get_tokenizer(self):
        return NS(
            apply_chat_template=lambda *a, enable_thinking, **k: "math"
            if enable_thinking
            else "short",
            encode=lambda s, add_special_tokens=True: [7]
            if s == "</think>"
            else [8]
            if add_special_tokens
            else self.prompt,
            decode=lambda seq, skip_special_tokens: {
                (3, 4, 5): "private",
                (2,): "５１。",
                (9,): "#### 4",
                (7, 9): "hidden #### 4",
                (10,): "",
            }[tuple(seq)],
            convert_tokens_to_ids=lambda s: 7,
            convert_ids_to_tokens=lambda token: "</think>",
            all_special_ids=[7],
        )

    def generate(self, request, params, use_tqdm):
        ids = request["prompt_token_ids"]
        assert self.depth in (1, 2)
        assert params.temperature == 0 and params.seed == 0 and not use_tqdm
        if params.ignore_eos:
            assert params.max_tokens == 2
            tokens = [0, 0]
        elif ids == [8]:
            assert params.max_tokens == probe.GSM_TOKENS
            tokens = [7, 9] if self.depth == 2 else [10]
        elif params.max_tokens == 1:
            tokens = [{(1,): 3, (1, 3): 99 if self.depth == 1 else 4, (1, 3, 4): 5}[tuple(ids)]]
        else:
            tokens = [3, 4, 5] if self.depth == 2 else [2]
        if not params.ignore_eos:
            self.inputs.append((self.depth, ids))
        self.tokens += len(tokens)
        choice = NS(
            token_ids=tokens, finish_reason="length" if params.max_tokens == len(tokens) else "stop"
        )
        return [NS(prompt_token_ids=ids, outputs=[choice], finished=True)]


def test_live_engine_steps_and_private_tokens_precede_generate_return(tmp_path, monkeypatch):
    from experiments.glm54_ascend.one_pass_progress import TOKEN_INTERVAL

    llm = Offline()
    public = tmp_path / "two_pass-progress.jsonl"
    local = tmp_path / "two_pass-tokens.jsonl"
    status = tmp_path / "two_pass.json"
    batches = [
        NS(outputs=[]),
        NS(outputs=[NS(new_token_ids=[154842])]),
        NS(outputs=[NS(new_token_ids=[67890] * TOKEN_INTERVAL)]),
        NS(outputs=[NS(new_token_ids=[67891])]),
    ]
    output = iter(batches).__next__
    core = llm.llm_engine.engine_core = NS(get_output=output)

    original = llm.generate
    monkeypatch.setattr(probe, "PROMPTS", (probe.Case("open", "open"),))

    def generate(request, params, use_tqdm):
        if params.ignore_eos:
            return original(request, params, use_tqdm)
        assert json.loads(status.read_bytes())["progress"]["stage"] == "short"
        assert core.get_output() is batches[0] and not local.read_bytes()
        progress = json.loads(status.read_bytes())["progress"]
        assert progress["engine_steps"] == 1 and progress["engine_tokens"] == 0
        assert core.get_output() is batches[1]
        assert json.loads(local.read_text())["token_ids"] == [154842]
        assert json.loads(status.read_bytes())["progress"]["engine_tokens"] == 1
        assert core.get_output() is batches[2]
        assert json.loads(status.read_bytes())["progress"]["engine_tokens"] == 1 + TOKEN_INTERVAL
        assert core.get_output() is batches[3]
        raise RuntimeError("private error")

    monkeypatch.setattr(llm, "generate", generate)
    with pytest.raises(RuntimeError, match="private error"):
        probe.measure(llm, tmp_path, "two_pass", {}, {"gsm_limit": 0})
    assert llm.depth is None and core.get_output is output
    assert [json.loads(line)["offset"] for line in local.read_text().splitlines()] == [
        0,
        1,
        1 + TOKEN_INTERVAL,
    ]
    info = json.loads(status.read_bytes())
    assert info["engine_observer"] and not info["quality"]["complete"]
    assert info["progress"]["engine_tokens"] == 2 + TOKEN_INTERVAL
    assert info["progress"]["exception"] == "RuntimeError"
    assert not (tmp_path / "two_pass-quality.json").exists()
    for path in (public, status):
        text = path.read_text()
        assert "private" not in text and "token_ids" not in text and "154842" not in text


def test_generation_is_saved_before_scoring_and_each_prefix_is_checkpointed(tmp_path, monkeypatch):
    llm = Offline()
    status = tmp_path / "two_pass.json"
    quality = tmp_path / "two_pass-quality.json"
    original_answer, original_generate = probe.final_answer, probe.generate

    def score(*args, **kwargs):
        saved = json.loads(quality.read_bytes())[0]
        assert saved["token_ids"] == [3, 4, 5] and "text" not in saved
        assert json.loads(status.read_bytes())["progress"]["event"] == "generated"
        return original_answer(*args, **kwargs)

    def generate(llm, prompt, count, **kwargs):
        if count == 1:
            saved = json.loads(quality.read_bytes())[0]
            assert saved["text"] == "private" and "teacher_forced" not in saved
            info = json.loads(status.read_bytes())
            assert info["progress"]["completed"] == len(prompt) - 1
            if len(prompt) == 3:
                raise ValueError("private details")
        return original_generate(llm, prompt, count, **kwargs)

    monkeypatch.setattr(probe, "final_answer", score)
    monkeypatch.setattr(probe, "generate", generate)
    with pytest.raises(ValueError, match="private details"):
        probe.measure(llm, tmp_path, "two_pass", {}, {"gsm_limit": 0})
    info = json.loads(status.read_bytes())
    assert llm.depth is None and not info["engine_observer"] and not info["quality"]["complete"]
    assert "teacher_forced_top1" not in info["quality"] and "exact" not in info["quality"]
    assert "top1" not in info["quality"]["short_prompts"][0]
    assert not list(tmp_path.glob("*.tmp"))
    log = (tmp_path / "two_pass-progress.jsonl").read_text()
    assert "private" not in log and "private" not in status.read_text()
    replay = [row for row in map(json.loads, log.splitlines()) if row["stage"] == "replay"]
    assert [row["completed"] for row in replay] == [0, 1, 2, 2]
    assert replay[-1] == info["progress"]
    assert replay[-1]["case"] == "arithmetic_en" and replay[-1]["positions"] == 3
    assert replay[-1]["event"] == "error"


def test_teacher_forces_past_divergence_and_keeps_answers_local(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "PROMPTS", (probe.Case("exact", "sum", "51"),))
    llm = Offline()
    a, b = {}, {}
    probe.measure(llm, tmp_path, "two_pass", a, {"gsm_limit": 0})
    probe.measure(llm, tmp_path, "one_pass", b, {"gsm_limit": 0})
    assert llm.depth is None
    assert a["quality"]["complete"] and b["quality"]["complete"]
    assert llm.inputs == [(depth, ids) for depth in [2, 1] for ids in ([1], [1], [1, 3], [1, 3, 4])]
    assert a["quality"]["teacher_forced_top1"] == 1
    assert a["quality"]["execution"]["passes"] == 2
    quality = b["quality"]
    assert quality["prefill_decode"]["tokens"] == 2 and quality["sampled_tokens"] == 6
    assert quality["execution"]["ranks"] == RANKS and quality["execution"]["passes"] == 1
    assert "gate1" not in quality["execution"]["calls_per_rank"]
    (row,) = quality["short_prompts"]
    assert row["top1"] == dict(matches=2, positions=3, first_difference=1, matching_prefix=1)
    assert row["correct"] and not row["same_generation"]
    assert quality["teacher_forced_top1"] == quality["replay_top1"] == 2 / 3
    assert quality["exact"]["wins"] == 1 and quality["gsm8k"] == "NOT_RUN"
    assert "private" not in json.dumps([a, b])
    assert "private" in (tmp_path / "two_pass-quality.json").read_text()
    assert json.loads((tmp_path / "one_pass-quality.json").read_bytes())[0]["teacher_forced"] == [
        3,
        99,
        5,
    ]


def test_shared_gsm_examples_and_scoring_protocol(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    monkeypatch.setenv("GSM8K_JSONL", str(path))
    path.write_text('{"question": "2+2", "answer": "#### 4"}\n' * 1319)
    settings = dict(gsm_limit=3, gsm_sha256=probe.file_digest(path))
    llm = Offline()
    a, b = {}, {}
    probe.measure(llm, tmp_path, "two_pass", a, settings)
    probe.measure(llm, tmp_path, "one_pass", b, settings)
    ref = a["quality"]["gsm8k"]
    alt = b["quality"]["gsm8k"]
    assert ref["ids"] == alt["ids"] and len(ref["ids"]) == 3
    assert ref["correct"] == alt["unparseable"] == alt["losses"] == 3
    assert alt["correct"] == alt["wins"] == alt["length_limited"] == 0
    assert b["quality"]["exact"]["total"] == 4 and len(b["quality"]["short_prompts"]) == 6
    assert "hidden" not in json.dumps([a, b])


@pytest.mark.parametrize("change", ["size", "prompt", "history"])
def test_invalid_reference_stops_and_restores_worker(tmp_path, change):
    llm = Offline()
    settings = {"gsm_limit": 0}
    probe.measure(llm, tmp_path, "two_pass", {}, settings)
    path = tmp_path / "two_pass-quality.json"
    previous = json.loads(path.read_bytes())
    if change == "size":
        previous.pop()
    elif change == "prompt":
        llm.prompt = [8]
    else:
        previous[0]["teacher_forced"].pop()
    path.write_text(json.dumps(previous))
    with pytest.raises(
        CheckFailed, match="incomplete_two_pass_reference|prompt_changed|missing_teacher"
    ):
        probe.measure(llm, tmp_path, "one_pass", {}, settings)
    assert llm.depth is None and not (tmp_path / "one_pass-quality.json").exists()


def test_short_answer_normalization_is_conservative():
    assert probe.normalize(" ５１。 ") == "51"
    assert probe.normalize("ToM!") == "tom"
    for text in ("", "The answer is 51", "51.5", "151", "5 1"):
        assert probe.normalize(text) != "51"


def test_replay_differs_from_decode_even_at_two_passes(tmp_path, monkeypatch):
    # Both depths agree under replay even though the original decode differs.
    monkeypatch.setattr(probe, "PROMPTS", (probe.Case("free", "free"),))
    generate = probe.generate

    def replay(llm, prompt, count, **kwargs):
        ids, reason = generate(llm, prompt, count, **kwargs)
        if count == 1 and prompt == [1, 3]:
            return [99], "length"
        return ids, reason

    monkeypatch.setattr(probe, "generate", replay)
    a, b = {}, {}
    llm = Offline()
    probe.measure(llm, tmp_path, "two_pass", a, {"gsm_limit": 0})
    probe.measure(llm, tmp_path, "one_pass", b, {"gsm_limit": 0})
    assert a["quality"]["teacher_forced_top1"] == b["quality"]["teacher_forced_top1"] == 2 / 3
    assert b["quality"]["replay_top1"] == 1
    assert "exact" not in b["quality"]


def test_missing_head_calls_cannot_hide_in_an_aggregate():
    rows = traces(1)
    for row in rows:
        row["calls"]["lm_head"] -= 1
    with pytest.raises(CheckFailed, match="invalid_depth_trace"):
        execution(rows, 1, sampled_tokens=5)


def test_bundled_gsm_sample_has_pinned_source_rows(monkeypatch):
    monkeypatch.delenv("GSM8K_JSONL", raising=False)
    settings = dict(
        gsm_limit=probe.GSM_SAMPLE_SIZE,
        gsm_sample=True,
        gsm_sha256="3df2314bb38cca6e93b6724dbe0c093e3220127a2d71e9b61dae1c0438ab7434",
    )
    cases = probe.gsm_cases(settings)
    assert [index for index, _ in cases] == [182, 392, 436, 526, 587, 617, 853, 1257]
    assert all(doc["answer"].startswith("#### ") for _, doc in cases)
    with pytest.raises(CheckFailed, match="gsm_sample_id_mismatch"):
        probe.gsm_cases(dict(settings, gsm_limit=7))


def test_two_step_smoke_rejects_premature_eos(monkeypatch):
    llm = Offline()
    choice = NS(token_ids=[0], finish_reason="stop")
    monkeypatch.setattr(
        llm,
        "generate",
        lambda *a, **kw: [NS(prompt_token_ids=[1], outputs=[choice], finished=True)],
    )
    with pytest.raises(CheckFailed, match="invalid_one_pass_generation"):
        probe.generate(llm, [1], 2, ignore_eos=True)


def test_eos_only_is_empty_and_incorrect(tmp_path, monkeypatch):
    llm = Offline()
    monkeypatch.setattr(probe, "PROMPTS", (probe.Case("closed", "answer", "42"),))
    generate = llm.generate

    def only_eos(request, params, use_tqdm):
        result = generate(request, params, use_tqdm)
        if params.max_tokens == probe.ANSWER_TOKENS:
            result[0].outputs[0].token_ids = [10]
        return result

    monkeypatch.setattr(llm, "generate", only_eos)
    info = {}
    probe.measure(llm, tmp_path, "two_pass", info, {"gsm_limit": 0})
    (row,) = info["quality"]["short_prompts"]
    assert not row["nonempty"] and not row["correct"]


def test_exact_is_available_before_the_open_prompts_finish(tmp_path, monkeypatch):
    generate = probe.generate

    def stop_at_open(llm, prompt, count, **kwargs):
        if count == probe.OPEN_TOKENS:
            raise RuntimeError("open request failed")
        return generate(llm, prompt, count, **kwargs)

    monkeypatch.setattr(probe, "generate", stop_at_open)
    with pytest.raises(RuntimeError, match="open request failed"):
        probe.measure(Offline(), tmp_path, "two_pass", {}, {"gsm_limit": 0})
    info = json.loads((tmp_path / "two_pass.json").read_bytes())
    assert info["progress"]["case"] == "explain_zh"
    assert info["quality"]["exact"]["total"] == 4 and not info["quality"]["complete"]
    assert "teacher_forced_top1" not in info["quality"]


@pytest.mark.parametrize("explore", [False, True])
def test_controller_runs_native_pair_and_exports_bounded_report(tmp_path, monkeypatch, explore):
    from experiments.glm54_ascend import m1

    monkeypatch.setenv("MODEL_DIR", "/models/local")
    monkeypatch.delenv("GSM8K_JSONL", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    data = dict(
        git_sha="a" * 40,
        dirty=False,
        interfaces=["model.py sha256=test"],
        checkpoint={"errors": []},
        packages={},
        before={},
        unresolved=[],
    )
    baseline = tmp_path / "0B"
    baseline.mkdir()
    state = dict(env=data, metrics=dict(status="COMPLETE", round="0B", started_utc="test"))
    if explore:
        state["metrics"]["status"] = "FAIL"
    original = json.dumps(state)
    (baseline / "state.json").write_text(original)
    monkeypatch.setattr(m1, "fingerprint", lambda *a: data)
    monkeypatch.setattr(m1, "evidence_gaps", lambda *a: ["model_revision"])
    monkeypatch.setattr(m1, "check_idle", lambda *a, **kw: None)
    monkeypatch.setattr(m1, "npu_snapshot", lambda *a: {})
    order = []

    def offline(run, job, timeout, row):
        order.append(job)
        settings = json.loads((run / "settings.json").read_bytes())
        assert settings["gsm_sample"] and settings["gsm_limit"] == probe.GSM_SAMPLE_SIZE
        assert settings.get("exploratory", False) == explore
        probe.measure(Offline(), run, job, row, settings)
        row.update(status="PASS", exit=0)

    monkeypatch.setattr(m1, "offline", offline)
    args = NS(
        round=m1.EXPLORE if explore else "one-pass",
        baseline=None if explore else baseline,
        allow_unpinned=True,
        one_pass_base_sha=None,
        gsm_sample=True,
        gsm_limit=0,
        dry_run=False,
        exclusive=True,
        timeout=3600,
        expect_fingerprint=m1.identity(data),
    )
    summary = dict(round=args.round)
    m1.run_plan(tmp_path, args, summary)
    assert order == ["two_pass", "one_pass"] and summary["status"] == "INCOMPLETE"
    assert (baseline / "state.json").read_text() == original
    if explore:
        assert summary["baseline_0B"] == "NOT_USED" and "baseline_git_sha" not in summary
        assert summary["scope"] == "exploratory" and summary["reference"] == "two_pass"
        assert summary["gaps"] == ["no_reviewed_0B", "image_digest", "model_revision"]
    else:
        assert summary["baseline_git_sha"] == data["git_sha"]
        assert summary["gaps"] == ["model_revision"]
    assert summary["jobs"]["two_pass"]["engine"] == summary["jobs"]["one_pass"]["engine"]
    text = m1.feedback(dict(summary, exit=2, elapsed_s=1))
    assert len(text.encode()) < m1.TOTAL_LIMIT
    assert "private" not in text and "hidden" not in text and "omitted" not in text
    assert "teacher_forced_top1" in text and "replay_top1" in text
    for job in order:
        rows = json.loads((tmp_path / f"{job}-quality.json").read_bytes())
        assert len(rows) == 6 + probe.GSM_SAMPLE_SIZE


@pytest.mark.parametrize(
    "args",
    [
        ["one-pass-explore"],
        ["one-pass-explore", "--baseline", "failed", "--expect-fingerprint", "a" * 64],
        ["one-pass-explore", "--one-pass-base-sha", "a" * 40, "--expect-fingerprint", "a" * 64],
        ["one-pass", "--expect-fingerprint", "a" * 64],
        ["stages", "--expect-fingerprint", "a" * 64],
        ["lifecycle", "--expect-fingerprint", "a" * 64],
        ["0B", "--gsm-sample"],
    ],
)
def test_exploration_cannot_substitute_for_reviewed_rounds(monkeypatch, args):
    from experiments.glm54_ascend import m1

    monkeypatch.setattr("sys.argv", ["m1", "--round", *args, "--exclusive"])
    with pytest.raises(SystemExit) as exc:
        m1.main()
    assert exc.value.code == 2


def make_tokenizer(kind):
    from tokenizers import AddedToken, Tokenizer, decoders, models
    from transformers import TokenizersBackend

    chars = "".join(chr(i) for i in range(32, 127)) + "\n"
    vocab = {token: i for i, token in enumerate(["<unk>", "<eos>", *chars])}
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    backend.decoder = decoders.Fuse()
    if kind == "ordinary":
        backend.add_tokens([AddedToken("</think>", normalized=False)])
    if kind == "special":
        backend.add_special_tokens(["</think>"])
    template = "{{ reasoning_effort | default('default') }} {{ messages[0].content }} <think>\n"
    return TokenizersBackend(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", chat_template=template
    )


def sample_settings():
    return dict(
        exploratory=True,
        gsm_sample=True,
        gsm_limit=probe.GSM_SAMPLE_SIZE,
        gsm_sha256=probe.file_digest(probe.GSM_SAMPLE),
    )


@pytest.mark.parametrize(
    "kind,expected,scorer",
    [
        ("ordinary", "added", ADDED_SCORER),
        ("split", "split", TEXT_SCORER),
        ("special", "special", SCORER_THINKING),
    ],
)
def test_real_tokenizers_and_always_thinking_template(
    tmp_path, monkeypatch, kind, expected, scorer
):
    """Run real BPE, Jinja and vLLM tokenizer loads without a checkpoint or devices."""
    tokenizer = make_tokenizer(kind)
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    monkeypatch.setenv("MODEL_DIR", str(model))
    settings = sample_settings()
    if kind != "special":
        with pytest.raises(ValueError, match="standalone"):
            thinking_close_id(tokenizer)
        with pytest.raises(CheckFailed, match="gsm_requires_special"):
            probe.prepare_inputs(tokenizer, dict(settings, exploratory=False), 4096)

    inputs = probe.prepare_inputs(tokenizer, settings, 4096)
    assert inputs.evidence["boundary"] == expected
    assert inputs.evidence["short_opens_thinking"] == 6
    assert inputs.evidence["gsm_prepared"] == inputs.evidence["gsm_opens_thinking"] == 8
    assert (inputs.evidence["close_tokens"] == 1) == (kind != "split")
    assert all(p.limit == probe.THINKING_TOKENS for p in inputs.short)
    assert tokenizer.decode(inputs.short[0].ids).startswith("low ")
    assert inputs.evidence["gsm_scorer"] == scorer
    llm = Offline()
    monkeypatch.setattr(llm, "get_tokenizer", lambda: tokenizer)
    math_prompts = [prompt.ids for _, _, prompt in inputs.math]

    def generate(llm, prompt, count, *, ignore_eos=False):
        if ignore_eos:
            tokens = [3, 4]
        elif count == 1:
            tokens = [5]
        else:
            answer = "#### 23" if prompt in math_prompts else "51"
            # A missing close must never expose a plausible answer from reasoning.
            text = ("private #### 999</think>" if llm.depth == 2 else "") + answer
            tokens = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        llm.tokens += len(tokens)
        return tokens, "length" if len(tokens) == count else "stop"

    monkeypatch.setattr(probe, "generate", generate)
    for job in ("two_pass", "one_pass"):
        info = {"tokenizer": probe.preflight(tmp_path, job, settings, 4096)}
        assert info["tokenizer"] == inputs.evidence
        probe.measure(llm, tmp_path, job, info, settings)
        assert "private" not in json.dumps(info)
        (tmp_path / f"{job}.json").write_text(json.dumps(info))
        rows = json.loads((tmp_path / f"{job}-quality.json").read_text())
        assert len(rows) == 14 and all("private" not in row["text"] for row in rows)
        quality = info["quality"]
        gsm = quality["gsm8k"]
        assert gsm["scorer"] == inputs.evidence["gsm_scorer"]
        if job == "two_pass":
            assert rows[0]["text"] == "51"
            assert quality["exact"]["correct"] == 1
            assert gsm["correct"] == 1 and gsm["missing_close"] == 0
        else:
            assert not rows[0]["text"] and quality["exact"]["correct"] == 0
            assert all(row["missing_close"] for row in quality["short_prompts"])
            assert gsm["unparseable"] == gsm["missing_close"] == 8 and gsm["correct"] == 0


def test_glm_observed_added_token_is_an_id_boundary_only_in_exploration():
    # Values from the W4A8 tokenizer report. Real BPE fixtures above use different IDs.
    close, eos = 154842, 154820
    tokenizer = NS(
        eos_token_id=eos,
        pad_token_id=eos,
        bos_token_id=None,
        unk_token_id=None,
        all_special_ids=[eos],
        added_tokens_decoder={
            154841: NS(content="<think>", special=False),
            close: NS(content=CLOSE, special=False),
            154851: NS(content="/nothink", special=False),
        },
        convert_tokens_to_ids=lambda s: close if s == CLOSE else None,
        convert_ids_to_tokens=lambda i: CLOSE if i == close else None,
        encode=lambda text, add_special_tokens: [close],
        decode=lambda ids, skip_special_tokens: {(close,): CLOSE, (42,): "#### 42"}[tuple(ids)],
    )
    with pytest.raises(ValueError, match="standalone"):
        thinking_close_id(tokenizer)
    boundary = detect_boundary(tokenizer, exploratory=True)
    assert boundary.kind == "added" and boundary.ids == (close,)
    assert final_answer(
        tokenizer, [154841, 42, close, 7, close, 42], needs_close=True, boundary=boundary
    ) == ("#### 42", False)
    assert final_answer(tokenizer, [154851, 42], needs_close=True, boundary=boundary) == ("", True)
    assert tokenizer.all_special_ids == [eos] and not tokenizer.added_tokens_decoder[close].special
    with pytest.raises(ValueError, match="standalone"):
        thinking_close_id(tokenizer)


def test_decoded_lookalike_cannot_substitute_for_an_added_id():
    tokenizer = make_tokenizer("ordinary")
    boundary = detect_boundary(tokenizer, exploratory=True)
    lookalike = make_tokenizer("split").encode("</think>#### 23", add_special_tokens=False)
    assert tokenizer.decode(lookalike) == "</think>#### 23"
    assert boundary.ids[0] not in lookalike
    assert final_answer(tokenizer, lookalike, needs_close=True, boundary=boundary) == ("", True)


@pytest.mark.parametrize("bad", ["missing", "content", "mapping", "reverse", "reserved"])
def test_unverified_added_marker_never_falls_back_to_literal_matching(bad):
    tokenizer = Offline().get_tokenizer()
    tokenizer.all_special_ids = []
    tokenizer.added_tokens_decoder = {7: NS(content=CLOSE, special=False)}
    tokenizer.decode = lambda *a, **k: CLOSE
    if bad == "missing":
        tokenizer.added_tokens_decoder.clear()
    elif bad == "content":
        tokenizer.added_tokens_decoder[7].content = "/nothink"
    elif bad == "mapping":
        tokenizer.convert_tokens_to_ids = lambda s: 8
    elif bad == "reverse":
        tokenizer.convert_ids_to_tokens = lambda i: "<think>"
    else:
        tokenizer.pad_token_id = 7
    assert detect_boundary(tokenizer, exploratory=True).scorer == "NOT_RUN"


@pytest.mark.parametrize("kind", ["unk", "eos", "mismatch"])
def test_incompatible_marker_does_not_cancel_paired_short_prompts(tmp_path, monkeypatch, kind):
    llm = Offline()
    tokenizer = llm.get_tokenizer()
    tokenizer.all_special_ids = []
    tokenizer.unk_token_id = 7 if kind == "unk" else 0
    tokenizer.eos_token_id = 7 if kind == "eos" else 10
    decode = tokenizer.decode
    tokenizer.decode = lambda ids, **kwargs: "?" if ids == [7] else decode(ids, **kwargs)
    monkeypatch.setattr(llm, "get_tokenizer", lambda: tokenizer)
    for job in ("two_pass", "one_pass"):
        info = {}
        probe.measure(llm, tmp_path, job, info, sample_settings())
        quality = info["quality"]
        assert quality["gsm8k"] == "NOT_RUN"
        assert quality["gsm8k_reason"] == (
            "no_roundtrip" if kind == "mismatch" else "invalid_or_reserved"
        )
        assert len(quality["short_prompts"]) == 6 and quality["execution"]["ranks"] == RANKS
        assert len(json.loads((tmp_path / f"{job}-quality.json").read_text())) == 6


def test_literal_boundaries_do_not_accept_unclosed_reasoning():
    tokenizer = make_tokenizer("split")
    for text, expected in (
        ("#### 51", ("", True)),
        ("first</think>51<think>unfinished", ("", True)),
        ("first</think>42</think> 51", ("51", False)),
        ("unfinished</thin", ("", True)),
        ("</think>", ("", False)),
    ):
        ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        assert final_answer(tokenizer, ids, needs_close=True) == expected


def test_optional_math_template_error_keeps_all_core_inputs_and_does_not_leak(monkeypatch):
    tokenizer = Offline().get_tokenizer()

    def render(*a, enable_thinking, **kw):
        if enable_thinking:
            raise ValueError("private template path")
        return "short"

    monkeypatch.setattr(tokenizer, "apply_chat_template", render)
    inputs = probe.prepare_inputs(tokenizer, sample_settings(), 4096)
    assert len(inputs.short) == 6 and not inputs.math
    assert inputs.evidence["boundary"] == "gsm_tokenization_failed"
    assert "private" not in json.dumps(inputs.evidence)
    with pytest.raises(ValueError, match="private template path"):
        probe.prepare_inputs(tokenizer, dict(sample_settings(), exploratory=False), 4096)
    with pytest.raises(CheckFailed, match="gsm_file_changed"):
        probe.prepare_inputs(tokenizer, dict(sample_settings(), gsm_sha256="changed"), 4096)


def test_gsm_generation_failure_remains_fatal_and_preserves_short_results(tmp_path, monkeypatch):
    llm = Offline()
    generate = probe.generate

    def fail_math(llm, prompt, count, **kwargs):
        if count == probe.GSM_TOKENS:
            raise RuntimeError("engine stopped")
        return generate(llm, prompt, count, **kwargs)

    monkeypatch.setattr(probe, "generate", fail_math)
    with pytest.raises(RuntimeError, match="engine stopped"):
        probe.measure(llm, tmp_path, "two_pass", {}, sample_settings())
    assert llm.depth is None
    rows = json.loads((tmp_path / "two_pass-quality.json").read_bytes())
    assert [r["id"] for r in rows] == [c.name for c in probe.PROMPTS]
    info = json.loads((tmp_path / "two_pass.json").read_text())
    assert info["progress"]["stage"] == "gsm8k" and info["progress"]["case"] == "gsm8k_182"
    assert info["quality"]["gsm8k"] == "IN_PROGRESS" and not info["quality"]["complete"]
    assert info["quality"]["gsm_completed"] == 0 and "exact" in info["quality"]


def test_partial_math_cannot_become_a_valid_reference(tmp_path, monkeypatch):
    llm = Offline()
    original = probe.generate
    math_calls = 0

    def generate(llm, prompt, count, **kwargs):
        nonlocal math_calls
        if count == probe.GSM_TOKENS:
            math_calls += 1
            if math_calls == 2:
                rows = json.loads((tmp_path / "two_pass-quality.json").read_bytes())
                assert rows[-1]["id"] == "gsm8k_182" and rows[-1]["correct"] is False
                raise RuntimeError("second math request")
        return original(llm, prompt, count, **kwargs)

    monkeypatch.setattr(probe, "generate", generate)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("vllm.tokenizers.get_tokenizer", lambda *a, **kw: llm.get_tokenizer())
    with pytest.raises(RuntimeError, match="second math request"):
        probe.measure(llm, tmp_path, "two_pass", {}, sample_settings())
    info = json.loads((tmp_path / "two_pass.json").read_bytes())
    assert info["quality"]["gsm_completed"] == 1 and info["quality"]["gsm8k"] == "IN_PROGRESS"
    assert info["progress"]["case"] == "gsm8k_392"
    with pytest.raises(CheckFailed, match="incomplete_two_pass_reference"):
        probe.preflight(tmp_path, "one_pass", sample_settings(), 4096)


def test_scorer_error_keeps_only_known_relative_frames(tmp_path):
    from experiments.glm54_ascend.export_feedback import diagnostic

    path = tmp_path / "local.log"
    path.write_text(
        '  File "/private/benchmarks/local_data.py", line 1, in private\n'
        '  File "/private/benchmarks/gsm8k.py", line 63, in thinking_close_id\n'
        "ValueError: private details\n"
    )
    data = diagnostic(path)
    assert data["last"]["frames"] == ["benchmarks/gsm8k.py:63 thinking_close_id"]
    assert "private" not in json.dumps(data)


def test_preflight_detects_drift_before_loading_or_arming_hooks(tmp_path, monkeypatch):
    from experiments.glm54_ascend import m1_job

    llm = Offline()
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("vllm.tokenizers.get_tokenizer", lambda *a, **kw: llm.get_tokenizer())
    first = probe.preflight(tmp_path, "two_pass", sample_settings(), 4096)
    (tmp_path / "two_pass.json").write_text(json.dumps({"tokenizer": first}))
    llm.prompt = [1, 2]
    monkeypatch.setattr(m1_job, "check_idle", lambda *a, **kw: None)
    monkeypatch.setattr(m1_job, "check_visible", lambda *a: None)
    monkeypatch.setattr(m1_job, "check_plugin", lambda *a: None)
    monkeypatch.setattr(m1_job, "npu_snapshot", lambda *a: {})
    monkeypatch.setattr(
        "vllm.LLM", lambda **kw: pytest.fail("must reject drift before loading weights")
    )
    with pytest.raises(CheckFailed, match="depth_tokenizer_changed"):
        m1_job.run_job(tmp_path, "one_pass", dict(sample_settings(), budget=2048), {})
    assert json.loads((tmp_path / "one_pass.json").read_text())["phase"] == "tokenizer"
    with pytest.raises(CheckFailed, match="engine_tokenizer_mismatch"):
        probe.measure(llm, tmp_path, "two_pass", {"tokenizer": first}, sample_settings())
    assert llm.depth is None and not llm.inputs
