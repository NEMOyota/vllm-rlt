"""No device imports in M1's controller. CPU contracts for evidence and comparisons."""

from __future__ import annotations

import json
import os
import subprocess
from functools import partial
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from experiments.glm54_ascend import check_glm54_stages as stages
from experiments.glm54_ascend import m1, m1_job
from experiments.glm54_ascend import probe_glm54_one_pass as ablation
from experiments.glm54_ascend.native_smoke import CheckFailed
from experiments.glm54_ascend.stage_probe import REGIONS
from experiments.glm54_ascend.worker_probe import ANCHORS

HERE = Path(__file__).resolve().parent.parent
LAUNCH = HERE / "experiments/glm54_ascend/run_m1.sh"


def test_static_cli_and_exclusive_gate(tmp_path):
    fake = tmp_path / "npu-smi"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o700)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", VLLM_API_KEY="secret-key")
    env.pop("MODEL_DIR", None)
    for args, status, code in ((["--dry-run"], "DRY_RUN", 0), ([], "FAIL", 1)):
        p = subprocess.run(
            ["bash", str(LAUNCH), "--round", "0B", "--output-root", str(tmp_path), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env=env,
            timeout=45,
        )
        assert p.returncode == code, p.stderr
        path = Path(p.stdout.split("RETURN_FILE=")[1].splitlines()[0])
        body = path.read_text()
        assert len(body.encode()) < 28000 and "secret-key" not in body
        assert str(tmp_path) not in body
        summary = json.loads(body.split("```json")[1].split("```")[0])
        assert summary["status"] == status
        assert all(j["status"] == "NOT_RUN" for j in summary["jobs"].values())
        assert not (path.parent / "plugins").exists()
        if code:
            assert summary["error"] == "exclusive_allocation_not_confirmed"


def test_process_private_plugin_registration_and_matched_options(tmp_path):
    plugin = m1.plugin_directory(tmp_path)
    (dist,) = distributions(path=[str(plugin)])
    assert {ep.group for ep in dist.entry_points if ep.name == "rlt"} == {
        "vllm.general_plugins",
        "vllm.platform_plugins",
    }
    for job in ("native", "two_pass", "one_pass"):
        env = m1.environment(tmp_path, job)
        assert str(plugin) not in env["PYTHONPATH"]
        assert env["VLLM_PLUGINS"] == m1.PLUGINS
    for job in ("L0", "L1", "rlt", "lifecycle"):
        env = m1.environment(tmp_path, job)
        assert str(plugin) in env["PYTHONPATH"]
        assert set(env["VLLM_PLUGINS"].split(",")) == (
            set(m1.PLUGINS.split(",")) - {"ascend_model"} | {"rlt"}
        )
    native = m1_job.options("native", 2048)
    rlt = m1_job.options("rlt", 2048)
    assert rlt.pop("worker_cls").endswith(".LoopNPUWorker")
    assert rlt.pop("scheduler_cls").endswith(".LoopAsyncScheduler")
    assert rlt == native and rlt["num_gpu_blocks_override"] == 128
    assert m1_job.options("lifecycle", 2048)["async_scheduling"] is False


def environment():
    return dict(
        git_sha="a" * 40,
        dirty=False,
        before=dict(
            exit=0,
            model_health=[("910B3", "OK")] * 8,
            processes_seen=False,
            hbm_mib_used_total=[[3445, 65536] for _ in range(8)],
        ),
        interfaces=["a.py sha256=111"],
        unresolved=[],
        checkpoint={"errors": [], "sha256": {"config.json": "hash"}},
        image_config_id="id",
        image_digest=None,
        model_revision=None,
        packages={},
    )


@pytest.mark.parametrize("fail_at", ["L0", "L1", "0B", None])
def test_first_round_stops_before_expensive_jobs(tmp_path, monkeypatch, fail_at):
    monkeypatch.setenv("MODEL_DIR", "/private")
    monkeypatch.setattr(m1, "fingerprint", lambda *a: environment())
    (tmp_path / "tcp").write_text("header\n")
    monkeypatch.setattr(m1, "check_idle", partial(m1.check_idle, net=tmp_path))
    seen = []

    def launch(job, row):
        seen.append(job)
        if job == fail_at:
            raise CheckFailed("stop")
        row["status"] = "PASS"
        return ["model_revision"]

    monkeypatch.setattr(m1, "offline", lambda run, job, timeout, row: launch(job, row))
    monkeypatch.setattr(m1, "native_round", lambda run, args, data, row: launch("0B", row))
    summary = {}
    args = NS(
        round="0B",
        dry_run=False,
        exclusive=True,
        gsm_limit=0,
        timeout=1,
        baseline=None,
        expect_fingerprint=m1.identity(environment()),
        allow_unpinned=False,
    )
    if fail_at:
        with pytest.raises(CheckFailed, match="stop"):
            m1.run_plan(tmp_path, args, summary)
        assert summary["phase"] == fail_at
        assert summary["jobs"][fail_at]["status"] == "FAIL"
    else:
        m1.run_plan(tmp_path, args, summary)
        assert summary["status"] == "INCOMPLETE" and summary["gaps"] == ["model_revision"]
    jobs = ["L0", "L1", "0B"]
    expected = jobs[: jobs.index(fail_at) + 1] if fail_at else jobs
    assert seen == expected
    assert all(summary["jobs"][j]["status"] == "NOT_RUN" for j in set(jobs) - set(expected))


@pytest.mark.parametrize("job", ["L0", "L1"])
def test_job_rechecks_memory_before_plugins(tmp_path, monkeypatch, job):
    (tmp_path / "tcp").write_text("header\n")
    monkeypatch.setenv("GLM54_EXCLUSIVE", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setattr(m1_job, "check_idle", partial(m1.check_idle, net=tmp_path))
    snapshot = environment()["before"]
    monkeypatch.setattr(m1_job, "npu_snapshot", lambda *args: snapshot)
    plugin = Mock(side_effect=CheckFailed("reached_plugin"))
    monkeypatch.setattr(m1_job, "check_plugin", plugin)
    with pytest.raises(CheckFailed, match="reached_plugin"):
        m1_job.run_job(tmp_path, job, {}, {})
    snapshot["hbm_mib_used_total"][-1][0] = 63000
    with pytest.raises(CheckFailed, match="busy_above"):
        m1_job.run_job(tmp_path, job, {}, {})
    plugin.assert_called_once_with(job)


def test_only_missing_provenance_can_be_diagnosed(monkeypatch):
    data = environment()
    state = dict(env=data, metrics={"status": "COMPLETE", "round": "0B"})
    gaps = ["image_digest", "model_revision"]
    monkeypatch.setattr(m1, "evidence_gaps", lambda *args: gaps)
    assert m1.check_baseline(state, data, True) == gaps
    with pytest.raises(CheckFailed, match="baseline_incomplete"):
        m1.check_baseline(state, data, False)
    for key in ("git_sha", "image_config_id", "image_digest", "model_revision", "packages"):
        with pytest.raises(CheckFailed, match="baseline_changed"):
            m1.check_baseline(state, {**data, key: "changed"}, True)
    for change in ({"interfaces": ["a.py sha256=222"]}, {"checkpoint": {"sha256": {}}}):
        with pytest.raises(CheckFailed, match="changed_files"):
            m1.check_baseline(state, {**data, **change}, True)
    gaps.append("missing_workers")
    with pytest.raises(CheckFailed, match="baseline_incomplete"):
        m1.check_baseline(state, data, True)
    state["metrics"]["round"] = "0A"
    with pytest.raises(CheckFailed, match="missing_native_baseline"):
        m1.check_baseline(state, data, True)


def test_timeout_stops_only_the_child_it_started(tmp_path, monkeypatch):
    proc = Mock()
    proc.wait.side_effect = subprocess.TimeoutExpired("test", 1)
    proc.poll.return_value = None
    launcher = Mock(return_value=proc)
    stop = Mock()
    monkeypatch.setattr(subprocess, "Popen", launcher)
    monkeypatch.setattr(m1.round0, "stop_server", stop)
    row = {}
    with pytest.raises(CheckFailed, match="timeout_L1"):
        m1.offline(tmp_path, "L1", 1, row)
    assert launcher.call_args.kwargs["start_new_session"] is True
    stop.assert_called_once_with(proc, row)


@pytest.mark.parametrize("fail", [False, True])
def test_driver_publishes_live_state_and_scopes_stack_collection(tmp_path, monkeypatch, fail):
    from experiments.glm54_ascend import one_pass_progress as progress

    timer, cancel = Mock(), Mock()
    monkeypatch.setattr(progress.faulthandler, "dump_traceback_later", timer)
    monkeypatch.setattr(progress.faulthandler, "cancel_dump_traceback_later", cancel)
    monkeypatch.setattr("sys.argv", ["m1_job", str(tmp_path), "two_pass"])
    (tmp_path / "settings.json").write_text("{}")
    path = tmp_path / "two_pass.json"

    def run_job(*args):
        assert json.loads(path.read_bytes()) == {"phase": "plugins", "status": "RUNNING"}
        assert not timer.call_args.kwargs["file"].closed
        if fail:
            raise RuntimeError("private details")

    monkeypatch.setattr(m1_job, "run_job", run_job)
    if fail:
        with pytest.raises(RuntimeError):
            m1_job.main()
    else:
        m1_job.main()
    timer.assert_called_once_with(
        progress.STACK_SAMPLE_S, repeat=True, file=timer.call_args.kwargs["file"]
    )
    assert timer.call_args.kwargs["file"].closed
    cancel.assert_called_once_with()
    assert json.loads(path.read_bytes())["status"] == ("FAIL" if fail else "PASS")
    assert "private" not in path.read_text()


@pytest.mark.parametrize("finished", [True, False])
def test_depth_heartbeats_read_checkpoints_without_renewing_deadline(
    tmp_path, monkeypatch, capsys, finished
):
    clock = NS(now=0)
    deadline = 2 * m1.HEARTBEAT_S + 3
    progress = dict(stage="replay", case="explain_zh", completed=23, positions=512)
    waits = []

    def wait(timeout):
        waits.append(timeout)
        clock.now += timeout
        if clock.now == 2 * m1.HEARTBEAT_S:
            m1_job.report(tmp_path, "two_pass", dict(phase="execute", progress=progress))
        if finished and clock.now == deadline:
            return 0
        assert clock.now <= deadline
        raise subprocess.TimeoutExpired("test", timeout)

    monkeypatch.setattr(m1, "time", NS(monotonic=lambda: clock.now, time=m1.time.time))
    row = {}
    args = (NS(wait=wait), tmp_path, "two_pass", deadline, row)
    if finished:
        assert m1.wait_for_depth(*args) == 0 and "timeout_snapshot" not in row
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            m1.wait_for_depth(*args)
        assert row["timeout_snapshot"]["progress"] == progress
        assert row["timeout_snapshot"]["elapsed_s"] == deadline
    assert waits == [m1.HEARTBEAT_S, m1.HEARTBEAT_S, 3]
    ticks = [json.loads(s.removeprefix("HEARTBEAT ")) for s in capsys.readouterr().out.splitlines()]
    assert ticks[0]["phase"] == "no_snapshot"
    assert ticks[1]["progress"] == progress and ticks[1]["checkpoint_age_s"] >= 0


def test_repeated_controls_bound_each_tensor_separately():
    a = torch.tensor([[1.0, 2.0]])
    ref = {"0.prelude": a, "0.coda": a, "0.anchor26": torch.tensor([[1, 2]])}
    drift = {**ref, "0.coda": a + 1}
    limit = stages.compare(ref, drift, None, {})
    stats = {}
    stages.compare(ref, drift, limit, stats)
    assert stats["coda"]["max_abs"] == 1 and stats["anchor26"] == 0
    with pytest.raises(CheckFailed, match="prelude_outside_native"):
        stages.compare(ref, {**ref, "0.prelude": a + 0.1}, limit, {})
    with pytest.raises(CheckFailed, match="mismatch_1_first_0_1"):
        stages.compare(ref, {**ref, "0.anchor26": torch.tensor([[1, 3]])}, None, {})
    with pytest.raises(CheckFailed, match="nonfinite"):
        stages.errors(a, a * float("nan"))
    with pytest.raises(CheckFailed, match="tensor_contract"):
        stages.errors(a, a.half())


@pytest.mark.parametrize("bad", ["reads", "order", "anchor", "position", "poison", "logits"])
def test_incomplete_traces_fail_even_if_both_sides_are_identical(bad):
    chunks = [
        dict(
            rows=1,
            positions=torch.tensor([i]),
            order=list(REGIONS.values()),
            reads=list(range(54, 82)),
            poisoned=True,
            topk={a: torch.zeros((1, 2048), dtype=torch.int32) for a in ANCHORS},
            **{key: torch.ones((1, 3)) for key in stages.FLOAT_KEYS},
        )
        for i in range(2)
    ]
    trace = dict(chunks=chunks, logits={i: torch.ones((1, 4)) for i in range(2)})
    stages.tensors(trace, 1, True, 1)
    if bad in ("reads", "order"):
        chunks[0][bad].pop()
    elif bad == "anchor":
        chunks[1]["topk"].pop(50)
    elif bad == "position":
        chunks[1]["positions"].zero_()
    elif bad == "poison":
        chunks[0]["poisoned"] = False
    else:
        trace["logits"].pop(0)
    with pytest.raises(CheckFailed):
        stages.tensors(trace, 1, True, 1)


def test_gsm_selection_is_local_and_pinned_by_file(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    monkeypatch.setenv("GSM8K_JSONL", str(path))
    path.write_text('{"question": "x", "answer": "#### 4"}\n' * 1319)
    settings = dict(gsm_limit=2, gsm_sha256=m1.digest(path))
    selected = ablation.gsm_cases(settings)
    assert len(selected) == 2 and selected == ablation.gsm_cases(settings)
    path.write_text("{}\n")
    with pytest.raises(CheckFailed, match="file_changed"):
        ablation.gsm_cases(settings)


def test_oversized_feedback_preserves_parseable_verdict():
    summary = dict(
        round="0B",
        status="FAIL",
        phase="L1",
        exit=1,
        elapsed_s=12,
        error="failed_L1",
        environment=environment(),
        jobs={"L1": {"status": "FAIL", "diagnostic": "接口" * 20000}},
    )
    text = m1.feedback(summary)
    assert len(text.encode()) < 28000
    result = json.loads(text.split("```json")[1].split("```")[0])
    assert result["error"] == "failed_L1" and "omitted" in result
    snapshot = dict(phase="execute", progress=dict(stage="smoke", engine_tokens=1))
    summary.update(
        round=m1.EXPLORE,
        phase="two_pass",
        error="timeout_two_pass",
        jobs={"two_pass": dict(status="FAIL", timeout_snapshot=snapshot, diagnostic="x" * 30000)},
    )
    text = m1.feedback(summary)
    assert len(text.encode()) < m1.TOTAL_LIMIT
    assert json.loads(text.split("```json")[1].split("```")[0])["progress"]["two_pass"] == snapshot
    snapshot["oversized"] = "x" * m1.TOTAL_LIMIT
    assert len(m1.feedback(summary).encode()) < m1.TOTAL_LIMIT


def test_one_pass_parent_is_explicit_and_only_probe_files_can_change(tmp_path, monkeypatch):
    # A separate, temporary repository checks actual Git history and changed paths.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    def commit(path):
        path = tmp_path / path
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(path.name)
        subprocess.run(["git", "add", str(path)], check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=t@example.org",
                "commit",
                "-qm",
                "test",
            ],
            check=True,
        )
        return m1.git("rev-parse", "HEAD")

    subprocess.run(["git", "init", "-q"], check=True)
    previous = dict(environment(), git_sha=commit("base"))
    state = dict(env=previous, metrics=dict(round="0B", status="COMPLETE", schema=3))
    data = dict(environment(), git_sha=commit("experiments/glm54_ascend/one_pass_trace.py"))
    gaps = ["model_revision"]
    monkeypatch.setattr(m1, "evidence_gaps", lambda *args: gaps)
    parent = previous["git_sha"]
    with pytest.raises(CheckFailed, match="changed_git_sha"):
        m1.check_baseline(state, data, True)
    assert m1.check_baseline(state, data, True, one_pass_base_sha=parent) == gaps
    with pytest.raises(CheckFailed, match="parent_mismatch"):
        m1.check_baseline(state, data, True, one_pass_base_sha="b" * 40)
    with pytest.raises(CheckFailed, match="baseline_incomplete"):
        m1.check_baseline(state, data, False, one_pass_base_sha=parent)
    with pytest.raises(CheckFailed, match="changed_packages"):
        m1.check_baseline(
            state, dict(data, packages={"torch": "changed"}), True, one_pass_base_sha=parent
        )
    gaps.append("missing_workers")
    with pytest.raises(CheckFailed, match="baseline_incomplete"):
        m1.check_baseline(state, data, True, one_pass_base_sha=parent)
    gaps.pop()
    state["metrics"]["schema"] = 2
    with pytest.raises(CheckFailed, match="parent_mismatch"):
        m1.check_baseline(state, data, True, one_pass_base_sha=parent)
    state["metrics"]["schema"] = 3
    changed = dict(environment(), git_sha=commit("vllm_rlt/model.py"))
    with pytest.raises(CheckFailed, match="parent_mismatch"):
        m1.check_baseline(state, changed, True, one_pass_base_sha=parent)
    state["env"] = data
    with pytest.raises(CheckFailed, match="unreviewed_changes"):
        m1.check_baseline(state, changed, True, one_pass_base_sha=data["git_sha"])


@pytest.mark.parametrize("which", ["stages", "lifecycle", "quick", "0B"])
def test_parent_override_not_exposed_to_other_rounds(monkeypatch, which):
    monkeypatch.setattr(
        "sys.argv",
        [
            "m1",
            "--round",
            which,
            "--baseline",
            "ignored",
            "--one-pass-base-sha",
            "a" * 40,
            "--expect-fingerprint",
            "b" * 64,
            "--dry-run",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        m1.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("scenario", ["released", "timeout", "process", "bad_inventory"])
def test_between_depths_only_waits_for_process_free_memory(tmp_path, monkeypatch, scenario):
    (tmp_path / "tcp").write_text("header\n")
    monkeypatch.setattr(m1, "check_idle", partial(m1.check_idle, net=tmp_path))
    sample = environment()["before"]
    sample["hbm_mib_used_total"][0][0] = 63000
    if scenario == "process":
        sample["processes_seen"] = True
    if scenario == "bad_inventory":
        sample["exit"] = 1
    clock = NS(now=0)

    def sleep(seconds):
        assert 0 < seconds <= m1.RELEASE_POLL_S
        clock.now += seconds
        if scenario == "released":
            sample["hbm_mib_used_total"][0][0] = 3446

    monkeypatch.setattr(m1, "time", NS(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(m1, "npu_snapshot", lambda *args: sample)
    if scenario == "released":
        assert m1.wait_for_hbm(tmp_path, exclusive=True) == m1.RELEASE_POLL_S
    else:
        with pytest.raises(CheckFailed):
            m1.wait_for_hbm(tmp_path, exclusive=True)
        assert clock.now == (m1.RELEASE_TIMEOUT_S if scenario == "timeout" else 0)
