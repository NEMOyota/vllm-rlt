"""Device-free checks for the bounded two-pass crash investigation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from experiments.glm54_ascend import depth_diagnostic as diag
from experiments.glm54_ascend import depth_evidence as evidence
from experiments.glm54_ascend import m1, m1_job
from experiments.glm54_ascend import probe_glm54_one_pass as probe
from experiments.glm54_ascend.native_smoke import CheckFailed
from tests.test_glm54_ascend_one_pass import Offline, make_tokenizer, sample_settings


class Resident(Offline):
    def __init__(self, run):
        super().__init__()
        self.run = run
        self.tokenizer = make_tokenizer("ordinary")
        self.scheduler = NS(
            has_requests=lambda: self.pending,
            has_unfinished_requests=lambda: False,
            get_kv_cache_usage=lambda: float(self.pending),
        )
        self.pending = False
        self.core = NS(
            batch_queue_size=2,
            batch_queue=[],
            deferred_step=None,
            scheduler=self.scheduler,
        )
        self.original_get_output = lambda: self.batch
        self.client = NS(engine_core=self.core, get_output=self.original_get_output)
        self.llm_engine.engine_core = self.client
        self.llm_engine.has_unfinished_requests = lambda: False
        self.llm_engine.step = self.step
        self.settings = sample_settings()
        self.evidence = probe.prepare_inputs(self.tokenizer, self.settings, 4096).evidence
        self.settings.update(diagnostic=True, expected_inputs=self.evidence["inputs_sha256"])
        self.info = dict(tokenizer=self.evidence, phase="execute")

    def step(self):
        if self.core.batch_queue:
            self.core.batch_queue.pop()
        else:
            self.pending = False
        return []

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, request, params, use_tqdm):
        assert params.ignore_eos and params.temperature == 0 and not use_tqdm
        assert not self.pending and not self.core.batch_queue
        stage = json.loads((self.run / "two_pass.json").read_bytes())["progress"]["stage"]
        ids = list(request["prompt_token_ids"])
        count = params.max_tokens
        self.inputs.append((stage, count, ids))
        assert (self.depth == 2) == (stage in {"traced", "replay"})
        assert (self.client.get_output is self.original_get_output) == (
            stage in {"native", "smoke", "restored"}
        )
        tokens = [154842] * count
        if stage == "traced":
            tokens[-1] += 1
        if self.depth:
            self.tokens += count
        for delta in [[], *([i] for i in tokens)]:
            self.batch = NS(outputs=[NS(new_token_ids=delta)])
            assert self.client.get_output() is self.batch
        self.core.batch_queue.append("lookahead")
        self.pending = True
        return [
            NS(
                prompt_token_ids=ids,
                finished=True,
                outputs=[NS(token_ids=tokens, finish_reason="length")],
            )
        ]


def test_same_engine_four_controls_one_prefix_and_no_quality_claim(tmp_path):
    llm = Resident(tmp_path)
    diag.diagnose(llm, tmp_path, llm.info, llm.settings)
    n = diag.LEG_TOKENS
    assert [(name, count) for name, count, _ in llm.inputs] == [
        ("smoke", 2),
        ("native", n),
        ("logged", n),
        ("traced", n),
        ("replay", 1),
        ("restored", n),
    ]
    prompt = llm.inputs[1][-1]
    assert all(ids == prompt for _, count, ids in llm.inputs if count == n)
    raw = json.loads((tmp_path / "two_pass-diagnostic-outputs.json").read_bytes())
    assert llm.inputs[4][-1] == prompt + raw["traced"][:-1]
    summary = llm.info["diagnosis"]
    assert summary["complete"] and summary["execution"]["passes"] == 2
    assert summary["sampled_tokens"] == n + 1 and summary["execution"]["restored"]
    assert summary["last_prefix"] == {"position": n - 1, "match": False}
    legs = summary["legs"]
    assert all(leg["drain_steps"] == 2 for leg in legs.values())
    assert legs["logged"]["engine_steps"] == n + 1 and legs["logged"]["engine_tokens"] == n
    assert legs["traced"]["vs_native"]["first_difference"] == n - 1
    assert legs["restored"]["vs_native"]["matches"] == n
    assert "first_token_ms" not in legs["native"] and legs["logged"]["first_token_ms"] >= 0
    assert llm.depth is None and llm.client.get_output is llm.original_get_output
    assert not (tmp_path / "two_pass-quality.json").exists()
    assert "quality" not in llm.info and "teacher_forced_top1" not in summary
    assert evidence.token_receipt(tmp_path / "two_pass-tokens.jsonl")["tokens"] == 2 * n + 1
    for key in ("token_ids", "154842", "prompt_ids", "private"):
        assert key not in json.dumps(llm.info)


class DirectResident(Resident):
    """Serial answers with an outstanding async notification at each depth boundary."""

    def __init__(self, run):
        super().__init__(run)
        self.settings.pop("diagnostic")
        self.settings["direct"] = True
        self.info = {}
        self.begins = []

    def collective_rpc(self, name, timeout, args=()):
        if name == "glm54_depth_begin":
            assert not self.pending and not self.core.batch_queue
            self.begins.append(args[0])
        return super().collective_rpc(name, timeout, args)

    def generate(self, request, params, use_tqdm):
        assert not self.pending and not self.core.batch_queue
        point = json.loads((self.run / "paired.json").read_bytes())["progress"]
        stage, case = point["stage"], point["case"]
        assert point["depth"] == ("two_pass" if self.depth == 2 else "one_pass")
        ids = list(request["prompt_token_ids"])
        self.inputs.append((self.depth, stage, case, ids))
        assert params.max_tokens <= probe.OPEN_TOKENS
        assert params.ignore_eos == (stage == "smoke")
        if stage == "smoke":
            tokens = [1, 2]
        elif stage == "replay":
            tokens = [self.tokenizer.eos_token_id]
        else:
            assert ids[-1:] == self.tokenizer.encode("</think>", add_special_tokens=False)
            answer = "51" if case == "arithmetic_en" else "private"
            if stage == "gsm8k":
                answer = "23" if self.depth == 2 else "2 or 23"
                if case == "gsm8k_1257":
                    self.core.batch_queue.append("lookahead")
                    self.pending = True
            tokens = self.tokenizer.encode(answer, add_special_tokens=False) + [
                self.tokenizer.eos_token_id
            ]
        self.tokens += len(tokens)
        self.batch = NS(outputs=[NS(new_token_ids=tokens)])
        self.client.get_output()
        finish = "length" if len(tokens) == params.max_tokens else "stop"
        return [
            NS(
                prompt_token_ids=ids,
                outputs=[NS(token_ids=tokens, finish_reason=finish)],
                finished=True,
            )
        ]


@pytest.mark.parametrize("direct", [False, True])
def test_controller_loads_exactly_one_native_engine_and_never_advances(
    tmp_path, monkeypatch, direct
):
    llm = DirectResident(tmp_path) if direct else Resident(tmp_path)
    loader = Mock(return_value=llm)
    llm.client.shutdown = Mock()
    monkeypatch.setattr("vllm.LLM", loader)
    monkeypatch.setattr("vllm.tokenizers.get_tokenizer", lambda *a, **kw: llm.tokenizer)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(m1_job, "check_idle", lambda *a, **kw: None)
    monkeypatch.setattr(m1_job, "check_visible", lambda *a: None)
    monkeypatch.setattr(m1_job, "check_plugin", lambda *a: None)
    monkeypatch.setattr(m1_job, "npu_snapshot", lambda *a: {})
    monkeypatch.setattr(m1_job, "inventory", lambda *a: {"tp_ep_dp": [8, 8, 1]})
    monkeypatch.setattr(m1, "check_idle", lambda *a, **kw: None)
    monkeypatch.setattr(m1, "check_visible", lambda *a: None)
    data = dict(
        git_sha="a" * 40,
        dirty=False,
        before={},
        checkpoint={"errors": []},
        interfaces=["model.py sha256=abc"],
        unresolved=[],
    )
    monkeypatch.setattr(m1, "fingerprint", lambda *a: data)

    def launch(run, job, timeout, row):
        assert job == ("paired" if direct else "two_pass")
        settings = json.loads((run / "settings.json").read_bytes())
        assert settings["direct" if direct else "diagnostic"] and settings["gsm_sample"]
        m1_job.run_job(run, job, settings, row)
        row.update(status="PASS", phase="done", exit=0)

    monkeypatch.setattr(m1, "offline", launch)
    args = NS(
        round=m1.DIRECT if direct else m1.DIAGNOSE,
        baseline=None,
        one_pass_base_sha=None,
        expect_fingerprint=m1.identity(data),
        expect_inputs=llm.settings["expected_inputs"],
        gsm_sample=False,
        gsm_limit=0,
        timeout=3600,
        allow_unpinned=False,
        dry_run=False,
        exclusive=True,
    )
    summary = dict(round=args.round)
    m1.run_plan(tmp_path, args, summary)
    loader.assert_called_once_with(model=str(tmp_path), **m1_job.options("two_pass", 2048))
    llm.client.shutdown.assert_called_once_with()
    assert summary["status"] == "INCOMPLETE" and summary["baseline_0B"] == "NOT_USED"
    if direct:
        assert summary["scope"] == "exploratory" and llm.begins == [2, 1]
        assert not llm.pending and not llm.core.batch_queue and llm.depth is None
        job = summary["jobs"]["paired"]
        tok = job["tokenizer"]
        assert tok["source_inputs_sha256"] == args.expect_inputs != tok["inputs_sha256"]
        assert tok["protocol"] == "direct_v1" and tok["gsm_scorer"] == probe.DIRECT_SCORER
        assert tok["gsm_opens_thinking"] == tok["short_opens_thinking"] == 0
        a, b = (job["depths"][key] for key in m1_job.DEPTHS)
        for depth, metrics in ((2, a), (1, b)):
            assert metrics["complete"] and metrics["execution"]["passes"] == depth
            assert metrics["execution"]["restored"] and metrics["drain_steps"] == 2
            assert metrics["exact"]["total"] == 4 and metrics["exact"]["correct"] == 1
            assert len(metrics["short_prompts"]) == 6 and metrics["gsm_completed"] == 8
        assert a["gsm8k"]["correct"] == b["gsm8k"]["losses"] == 1
        assert b["gsm8k"]["unparseable"] == 8 and b["replay_top1"] == 1
        assert a["positions"] == b["positions"] > 0
        assert [r[1:] for r in llm.inputs if r[0] == 2] == [r[1:] for r in llm.inputs if r[0] == 1]
        assert "private" in (tmp_path / "one_pass-quality.json").read_text()
    else:
        assert summary["scope"] == "diagnostic"
        assert summary["jobs"]["one_pass"]["status"] == "NOT_RUN"
        assert summary["jobs"]["two_pass"]["diagnosis"]["complete"]
    text = m1.feedback(dict(summary, exit=2, elapsed_s=1))
    assert len(text.encode()) < m1.TOTAL_LIMIT and "omitted" not in text
    assert "token_ids" not in text and "prompt_ids" not in text and "private" not in text


@pytest.mark.parametrize("failure", ["source", "kv", "rank"])
def test_direct_never_switches_after_bad_reference(tmp_path, failure):
    llm = DirectResident(tmp_path)
    if failure == "source":
        llm.settings["expected_inputs"] = "0" * 64
    elif failure == "kv":
        llm.scheduler.get_kv_cache_usage = lambda: float(bool(llm.begins))
    else:
        rpc = llm.collective_rpc

        def partial(name, **kwargs):
            rows = rpc(name, **kwargs)
            return rows[:-1] if name == "glm54_depth_end" else rows

        llm.collective_rpc = partial
    with pytest.raises(
        CheckFailed, match="direct_source_inputs_changed|kv_not_released|missing_ranks"
    ):
        probe.measure_pair(llm, tmp_path, llm.info, llm.settings)
    assert llm.depth is None and 1 not in llm.begins
    assert not (tmp_path / "one_pass-quality.json").exists()


def test_direct_scores_only_complete_answers():
    doc = {"answer": "#### 23"}
    for text in ("2 or 23", "23 kg", "23\n#### 23", "23,0", ""):
        assert probe.score_direct_number(doc, text, "stop")["unparseable"]
    assert probe.score_direct_number(doc, "23", "length")["unparseable"]
    assert probe.score_direct_number(doc, "23.0", "stop")["correct"]
    t = make_tokenizer("ordinary")
    ids = t.encode("private</think>23", add_special_tokens=False)
    assert probe.direct_answer(t, ids) == ("", True)


@pytest.mark.parametrize(
    "flags",
    [
        ["--round", "one-pass-diagnose"],
        ["--round", "one-pass-diagnose", "--expect-inputs", "short"],
        ["--round", "one-pass-diagnose", "--expect-inputs", "1" * 64, "--gsm-sample"],
        ["--round", "one-pass-explore", "--expect-inputs", "1" * 64],
        ["--round", "one-pass-direct"],
        ["--round", "one-pass-direct", "--expect-inputs", "1" * 64, "--gsm-limit", "2"],
    ],
)
def test_diagnostic_cli_cannot_select_a_quality_run(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["m1", "--expect-fingerprint", "a" * 64, *flags])
    with pytest.raises(SystemExit) as exc:
        m1.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("error", ["inputs", "observer", "replay"])
def test_diagnostic_is_fail_closed_and_unhooks(tmp_path, error, monkeypatch):
    llm = Resident(tmp_path)
    if error == "inputs":
        llm.settings["expected_inputs"] = "0" * 64
        monkeypatch.setenv("MODEL_DIR", str(tmp_path))
        monkeypatch.setattr("vllm.tokenizers.get_tokenizer", lambda *a, **kw: llm.tokenizer)
        with pytest.raises(CheckFailed, match="diagnostic_inputs_changed"):
            probe.preflight(tmp_path, "two_pass", llm.settings, 4096)
    elif error == "observer":

        class ReadOnlyClient:
            engine_core = llm.core

            @property
            def get_output(self):
                return llm.original_get_output

        llm.client = llm.llm_engine.engine_core = ReadOnlyClient()
    else:
        original = llm.generate

        def fail(request, params, use_tqdm):
            if params.max_tokens == 1:
                raise CheckFailed("replay_error")
            return original(request, params, use_tqdm)

        llm.generate = fail
    with pytest.raises(CheckFailed, match="diagnostic_inputs|observer_unavailable|replay_error"):
        diag.diagnose(llm, tmp_path, llm.info, llm.settings)
    assert llm.depth is None and llm.client.get_output is llm.original_get_output
    assert not llm.info.get("diagnosis", {}).get("complete")
    assert "restored" not in [row[0] for row in llm.inputs]
    if error == "inputs":
        assert not llm.inputs
    if error == "replay":
        assert "traced" in json.loads((tmp_path / "two_pass-diagnostic-outputs.json").read_bytes())


@pytest.mark.parametrize("bad", ["unfinished", "pending", "deferred", "kv", "output", "queue"])
def test_drain_fails_on_unfinished_or_unexpected_state(tmp_path, bad):
    llm = Resident(tmp_path)
    llm.pending = True
    if bad == "unfinished":
        llm.llm_engine.has_unfinished_requests = lambda: True
    elif bad == "pending":
        llm.scheduler.has_unfinished_requests = lambda: True
    elif bad == "deferred":
        llm.core.deferred_step = object()
    elif bad == "kv":
        llm.scheduler.get_kv_cache_usage = lambda: 0.5
    else:
        llm.llm_engine.step = lambda: [object()] if bad == "output" else []
    with pytest.raises(CheckFailed, match="diagnostic_"):
        diag.drain(llm.llm_engine, 0.0)


def test_crash_signal_precedes_cleanup_and_is_not_a_periodic_sample(tmp_path, monkeypatch):
    proc = Mock(returncode=-11)
    proc.wait.return_value = proc.poll.return_value = -11

    def launch(cmd, **kwargs):
        assert kwargs["env"]["PYTHONFAULTHANDLER"] == "1"
        kwargs["stdout"].write(
            b"Fatal Python error: Segmentation fault\n"
            b"Current thread 0x7123 (most recent call first):\n"
            b'  File "/private/vllm/v1/engine/core.py", line 32 in step\n'
            b"Thread 0x123 (most recent call first):\n"
            b'  File "/private/torch/other.py", line 1 in other\n'
        )
        kwargs["stdout"].flush()
        return proc

    def cleanup(child, row):
        row.update(forced_kill=True, exit_before_shutdown=child.poll())

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(m1.round0, "stop_server", cleanup)
    (tmp_path / "two_pass-stacks.log").write_text(
        "Periodic samples every 120s from 2026-12-26T02:00:00Z.\n" + "Timeout (0:02:00)!\n" * 6
    )
    row = {}
    with pytest.raises(CheckFailed, match="failed_two_pass"):
        m1.offline(tmp_path, "two_pass", 3600, row)
    assert row["child_signal"] == "SIGSEGV" and row["exit_before_shutdown"] == row["exit"] == -11
    assert row["forced_kill"] and row["status"] == "FAIL" and "timeout_snapshot" not in row
    signals = row["local_evidence"]
    assert signals["periodic"]["last_scheduled_utc"] == "2026-12-26T02:12:00Z"
    assert signals["fatal"] == dict(
        fatal="Segmentation fault", frames=["vllm/v1/engine/core.py:32 step"]
    )
    assert "private" not in json.dumps(row)


def test_job_disables_periodic_dumps_only_for_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["m1_job", str(tmp_path), "two_pass"])
    (tmp_path / "settings.json").write_text('{"exploratory":true,"diagnostic":true}')
    monkeypatch.setattr(m1_job, "driver_stacks", lambda *a: pytest.fail("periodic timer armed"))
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", "old")

    def run_job(run, job, settings, info):
        assert not info["periodic_stacks"] and "fatal_handler" in info
        assert os.environ["ASCEND_PROCESS_LOG_PATH"] == str(tmp_path / "two_pass-ascend")

    monkeypatch.setattr(m1_job, "run_job", run_job)
    m1_job.main()
    assert not (tmp_path / "two_pass-stacks.log").exists()
