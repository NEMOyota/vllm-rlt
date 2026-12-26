"""Exercise the host guard without Docker, a listener or NPU hardware."""

import json
from types import SimpleNamespace

import pytest

from experiments.glm54_ascend import one_pass_host as host
from experiments.glm54_ascend.export_feedback import TOTAL_LIMIT
from experiments.glm54_ascend.npu_inventory import IDLE_HIGH_WATER_MIB


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "busy",
        "listener",
        "failed",
        "changed",
        "leak",
        "diagnose",
        "diagnose_partial",
        "diagnose_digest",
        "diagnose_extra",
        "direct",
        "direct_partial",
        "direct_digest",
        "direct_not_restored",
        "decode-graph",
        "prefill-graph",
        "aclgraph",
        "aclgraph_partial",
        "w",
        "w_partial",
        "w_digest",
    ],
)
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
        diagnose_inputs_sha256="d" * 64 if case.startswith("diagnose") else None,
        direct_inputs_sha256="d" * 64 if case.startswith("direct") else None,
        graph_round=case.split("_")[0] if "graph" in case else None,
    )
    launched: list[list[str]] = []
    if case.startswith("w"):
        args.w_series = "both"
        args.sharegpt = tmp_path / "inputs.json"
        args.sharegpt.write_text("[]")
        args.sharegpt_sha256 = "e" * 64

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
        assert "--baseline" not in cmd
        if case.startswith("w"):
            assert cmd[cmd.index("--round") + 1] == "w-both"
            assert f"RLT_SHAREGPT_PATH={args.sharegpt}" in cmd
            assert f"RLT_SHAREGPT_SHA256={args.sharegpt_sha256}" in cmd
            assert int(cmd[cmd.index("--timeout") + 1]) == host.SERIES_TIMEOUT_S
        elif args.graph_round:
            assert cmd[cmd.index("--round") + 1] == args.graph_round
            assert "--gsm-sample" not in cmd
        elif args.direct_inputs_sha256:
            assert cmd[cmd.index("--round") + 1] == "one-pass-direct"
            assert cmd[cmd.index("--expect-inputs") + 1] == args.direct_inputs_sha256
            assert "--gsm-sample" not in cmd
        elif args.diagnose_inputs_sha256:
            assert cmd[cmd.index("--round") + 1] == "one-pass-diagnose"
            assert cmd[cmd.index("--expect-inputs") + 1] == args.diagnose_inputs_sha256
            assert "--gsm-sample" not in cmd
        else:
            assert cmd[cmd.index("--round") + 1] == "one-pass-explore"
            assert "--gsm-sample" in cmd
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
        if case.startswith("w"):
            data.update(
                round="w-both",
                w_complete=case != "w_partial",
                settings=dict(
                    sharegpt_sha256="wrong" if case == "w_digest" else args.sharegpt_sha256
                ),
            )
        if args.diagnose_inputs_sha256:
            data.update(scope="diagnostic", round="one-pass-diagnose")
            data["jobs"]["two_pass"].update(
                tokenizer=dict(inputs_sha256="bad" if case == "diagnose_digest" else "d" * 64),
                diagnosis=dict(complete=case != "diagnose_partial"),
            )
            data["jobs"]["one_pass"]["status"] = "PASS" if case == "diagnose_extra" else "NOT_RUN"
        if args.direct_inputs_sha256:
            data["round"] = "one-pass-direct"
            data["jobs"] = dict(
                paired=dict(
                    status="PASS",
                    tokenizer=dict(
                        protocol="direct_v1",
                        gsm_prepared=8,
                        source_inputs_sha256="bad" if case == "direct_digest" else "d" * 64,
                    ),
                    depths={
                        key: dict(
                            complete=True,
                            gsm_completed=7 if case == "direct_partial" and count == 1 else 8,
                            execution=dict(passes=count, restored=case != "direct_not_restored"),
                        )
                        for key, count in (("two_pass", 2), ("one_pass", 1))
                    },
                )
            )
        if args.graph_round:
            data["round"] = args.graph_round
            if args.graph_round == "aclgraph":
                data["jobs"] = dict(
                    aclgraph=dict(
                        status="PASS",
                        decode=dict(complete=True),
                        prefill=dict(complete=case != "aclgraph_partial"),
                    )
                )
            else:
                key = "prefill" if case == "prefill-graph" else "graph"
                data["jobs"] = {key: dict(status="PASS", comparison=dict(complete=True))}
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
    success = case in ("ok", "diagnose", "direct", "decode-graph", "prefill-graph", "aclgraph", "w")
    assert host.run(args) == (0 if success else 1)
    output = capsys.readouterr().out
    assert ("EXPLORATION=COLLECTED" in output) == (case == "ok")
    assert ("DIAGNOSTIC=COLLECTED" in output) == (case == "diagnose")
    assert ("DIRECT=COLLECTED" in output) == (case == "direct")
    assert ("W_SERIES=COLLECTED" in output) == (case == "w")
    for marker in ("ACLGRAPH", "PREFILL_GRAPH", "DECODE_GRAPH"):
        assert (marker + "=COLLECTED" in output) == (case == marker.lower().replace("_", "-"))
    with pytest.raises(SystemExit, match="already_run"):
        host.run(args)
    assert len(launched) == 1
