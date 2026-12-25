"""Exercise the host guard without Docker, a listener or NPU hardware."""

import json
from types import SimpleNamespace

import pytest

from experiments.glm54_ascend import one_pass_host as host
from experiments.glm54_ascend.export_feedback import TOTAL_LIMIT
from experiments.glm54_ascend.npu_inventory import IDLE_HIGH_WATER_MIB


@pytest.mark.parametrize("case", ["ok", "busy", "listener", "failed", "changed", "leak"])
def test_exploration_host(tmp_path, monkeypatch, capsys, case):
    work = tmp_path / "run"
    work.mkdir(mode=0o700)
    monkeypatch.setattr(host, "WORK", work)
    monkeypatch.setattr(host, "REPO", work / "repo")
    monkeypatch.setattr(host, "RELEASE_TIMEOUT_S", 0)
    assert host.FEEDBACK_LIMIT_BYTES == TOTAL_LIMIT
    args = SimpleNamespace(
        container="test",
        mount=[tmp_path, tmp_path],
        commit="b" * 40,
        image_config_id="sha256:" + "a" * 64,
        model="/mnt/model",
        expect_fingerprint="c" * 64,
    )
    launched = []

    def read(*cmd):
        if cmd[:2] == ("docker", "inspect"):
            return json.dumps(
                [
                    dict(
                        Id="id",
                        Image=args.image_config_id,
                        State=dict(Running=True, Paused=False, StartedAt="time"),
                        HostConfig=dict(NetworkMode="host"),
                        Mounts=[dict(Source=str(tmp_path), Destination=str(tmp_path), RW=True)],
                    )
                ]
            )
        if cmd[:2] == ("docker", "image"):
            return "null"
        if cmd[:2] == ("docker", "top"):
            return "1 0 init\n" + ("2 1 worker" if launched and case == "leak" else "")
        if cmd[0] == "git":
            return args.commit if cmd[-1] == "HEAD" else ""
        if cmd[:2] == ("docker", "exec"):
            assert "preflight" in cmd and "MODEL_REVISION=" in cmd
            return ""
        if cmd[0] == "ss":
            return "LISTEN" if case == "listener" and cmd[-1].endswith(":8078") else ""
        assert cmd == ("npu-smi", "info")
        rows = "".join(f"| {i} 910B3 | OK | {IDLE_HIGH_WATER_MIB} / 65536 |\n" for i in range(8))
        return (
            "HBM-Usage\n"
            + rows
            + ("| 0 0 | 19 |" if case == "busy" else "No running processes found")
        )

    def launch(cmd, **kwargs):
        launched.append(cmd)
        assert cmd[cmd.index("--round") + 1] == "one-pass-explore"
        assert "--baseline" not in cmd and "--gsm-sample" in cmd
        path = work / "runs" / "m1-test"
        path.mkdir(parents=True)
        data = dict(
            exit=2,
            status="INCOMPLETE",
            phase="done",
            scope="exploratory",
            round="one-pass-explore",
            fingerprint=args.expect_fingerprint,
            gaps=["no_reviewed_0B"],
            baseline_0B="NOT_USED",
            environment=dict(git_sha="wrong" if case == "changed" else args.commit),
            jobs=dict(
                two_pass=dict(status="PASS"),
                one_pass=dict(status="FAIL" if case == "failed" else "PASS"),
            ),
        )
        (path / "summary.json").write_text(json.dumps(data))
        (path / "feedback.md").write_text("test")
        return 2

    monkeypatch.setattr(host, "read", read)
    monkeypatch.setattr(host.sp, "call", launch)
    if case in ("busy", "listener"):
        with pytest.raises(SystemExit, match="busy_or_changed"):
            host.run(args)
        assert not launched and not (work / "run.started").exists()
        return
    assert host.run(args) == (0 if case == "ok" else 1)
    assert ("EXPLORATION=COLLECTED" in capsys.readouterr().out) == (case == "ok")
    with pytest.raises(SystemExit, match="already_run"):
        host.run(args)
    assert len(launched) == 1
