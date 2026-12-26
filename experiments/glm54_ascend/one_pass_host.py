"""Launch one offline comparison or diagnostic in a private checkout."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess as sp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO.parent
RUNNER = "experiments/glm54_ascend/run_m1.sh"
RELEASE_TIMEOUT_S = 120
POLL_S = 5
PREFLIGHT_TIMEOUT_S = 120
# The series keeps one engine alive for the complete matrix, including
# serial 4096-token inputs and natural-EOS requests. This is a per-arm limit.
SERIES_TIMEOUT_S = 12 * 60 * 60
# Mirror export_feedback.TOTAL_LIMIT without loading container packages on the host.
FEEDBACK_LIMIT_BYTES = 28_000
GRAPH_ROUNDS = {
    "decode-graph": ("graph", ("comparison",)),
    "prefill-buckets": ("buckets", ("buckets",)),
    "prefill-graph": ("prefill", ("comparison",)),
    "aclgraph": ("aclgraph", ("decode", "prefill")),
    "hybrid-dp4": ("dp4", ("hybrid",)),
    "hybrid-dp2": ("dp2", ("hybrid",)),
}


def require(ok, reason):
    if not ok:
        raise SystemExit("BLOCKED " + reason)


def read(*args):
    return sp.check_output(args, timeout=PREFLIGHT_TIMEOUT_S, text=True).strip()


def container(args):
    (info,) = json.loads(read("docker", "inspect", args.container))
    state = info["State"]
    require(state["Running"] and not state["Paused"], "container_state")
    require(info["Image"] == args.image_config_id, "image_config_id")
    require(info["HostConfig"]["NetworkMode"] == "host", "network")
    mounts = {(m["Source"], m["Destination"], m["RW"]) for m in info["Mounts"]}
    require((*map(str, args.mount), True) in mounts, "mount")
    return info["Id"], state["StartedAt"]


def idle(cid, before=None):
    ports = [port for port in (8078, 18123) if read("ss", "-H", "-ltn", f"sport = :{port}")]
    table = read("docker", "top", cid, "-eo", "pid,ppid,comm")
    pids = {int(m) for m in re.findall(r"^\s*(\d+)\s+", table, re.M)}
    require(pids, "container_process_table")
    busy = bool(re.search(r"vllm|enginecore|apiserver", table, re.I))
    inventory = Path(__file__).with_name("npu_inventory.py")
    data = json.loads(
        sp.check_output(
            [sys.executable, "-I", "-B", str(inventory)],
            input=read("npu-smi", "info").encode(),
            timeout=30,
        )
    )
    extra = len(pids - before) if before is not None else 0
    print(
        "CHECK",
        json.dumps(
            dict(
                listeners=ports,
                new_pids=extra,
                engine=busy,
                idle_error=data["idle_error"],
                hbm_mib=[x for x, _ in data["hbm_mib_used_total"]],
            )
        ),
        flush=True,
    )
    return set() if ports or extra or busy or data["idle_error"] else pids


def command(args, cid):
    host, mount = args.mount
    repo = mount / REPO.relative_to(host)
    direct = getattr(args, "direct_inputs_sha256", None)
    expected = direct if direct is not None else getattr(args, "diagnose_inputs_sha256", None)
    mode = ["one-pass-explore", "--gsm-sample"]
    series = getattr(args, "w_series", None)
    if series:
        mode = [f"w-{series}"]
    elif getattr(args, "graph_round", None):
        mode = [args.graph_round]
    elif expected is not None:
        require(re.fullmatch("[0-9a-f]{64}", expected), "input_digest")
        mode = [
            "one-pass-direct" if direct is not None else "one-pass-diagnose",
            "--expect-inputs",
            expected,
        ]
    require(REPO.name == "repo" and WORK.stat().st_mode & 0o077 == 0, "private_workdir")
    require(not (WORK / "runs").exists() and not (WORK / "run.started").exists(), "already_run")
    require(read("git", "-C", REPO, "rev-parse", "HEAD") == args.commit, "commit")
    require(not read("git", "-C", REPO, "status", "--porcelain"), "dirty")
    digests = json.loads(
        read("docker", "image", "inspect", "-f", "{{json .RepoDigests}}", args.image_config_id)
    )
    hashes = {s.rsplit("@", 1)[-1] for s in digests or [] if "@" in s}
    env = dict(
        MODEL_DIR=str(args.model),
        IMAGE_CONFIG_ID=args.image_config_id,
        IMAGE_DIGEST=next(iter(hashes)) if len(hashes) == 1 else "",
        MODEL_REVISION="",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="safe.directory",
        GIT_CONFIG_VALUE_0=str(repo),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_PROC_BIND="false",
        OMP_NUM_THREADS="128",
        HCCL_BUFFSIZE="1024",
        HCCL_OP_EXPANSION_MODE="AIV",
        HCCL_EXEC_TIMEOUT="3600",
        HCCL_CONNECT_TIMEOUT="1200",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="3000",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
    )
    if series:
        require(args.sharegpt and args.sharegpt.is_file(), "missing_local_sharegpt")
        path = args.sharegpt.resolve()
        require(
            host in path.parents and REPO not in path.parents, "sharegpt_outside_mount_or_in_repo"
        )
        require(re.fullmatch("[0-9a-f]{64}", args.sharegpt_sha256 or ""), "sharegpt_digest")
        env.update(
            RLT_SHAREGPT_PATH=str(mount / path.relative_to(host)),
            RLT_SHAREGPT_SHA256=args.sharegpt_sha256,
        )
    base = ["docker", "exec", "-w", str(repo)]
    for key, value in env.items():
        base.extend(["-e", f"{key}={value}"])
    base.append(cid)
    read(
        *base,
        "bash",
        "-ec",
        'test "$(git rev-parse HEAD)" = "$1"; test -w ..; '
        "for f in config.json model.safetensors.index.json quant_model_description.json; "
        'do test -r "$MODEL_DIR/$f"; done; bash -n "$2"',
        "preflight",
        args.commit,
        RUNNER,
    )
    return base + [
        "bash",
        RUNNER,
        "--round",
        *mode,
        "--exclusive",
        "--expect-fingerprint",
        args.expect_fingerprint,
        "--output-root",
        str(repo.parent / "runs"),
        "--timeout",
        str(SERIES_TIMEOUT_S if series else 3600),
    ]


def run(args):
    identity = container(args)
    cid = identity[0]
    argv = command(args, cid)
    before = idle(cid)
    require(before and container(args) == identity, "busy_or_changed")
    (WORK / "run.started").touch(exist_ok=False)
    print("HOST_SHA=" + args.commit, flush=True)
    try:
        with (WORK / "local.log").open("x") as log:
            code = sp.call(argv, stdout=log, stderr=sp.STDOUT)
        print(f"ROUND_EXIT={code}", flush=True)
    finally:
        end = time.monotonic() + RELEASE_TIMEOUT_S
        released = idle(cid, before)
        while not released and time.monotonic() < end:
            time.sleep(POLL_S)
            released = idle(cid, before)
        ok = bool(released) and container(args) == identity
        print("RELEASE=" + ("PASS" if ok else "CHECK_LOCALLY"), flush=True)
    reports = list((WORK / "runs").glob("m1-*/feedback.md"))
    if len(reports) != 1 or not 0 < reports[0].stat().st_size < FEEDBACK_LIMIT_BYTES:
        print("HOST_FEEDBACK=UNAVAILABLE")
        return 1
    print("HOST_FEEDBACK=" + str(reports[0]))
    summary = json.loads(reports[0].with_name("summary.json").read_bytes())
    statuses = [
        summary.get("jobs", {}).get(job, {}).get("status") for job in ("two_pass", "one_pass")
    ]
    validated = (
        ok
        and code == summary["exit"] == 2
        and summary["status"] == "INCOMPLETE"
        and summary["phase"] == "done"
        and summary.get("fingerprint") == args.expect_fingerprint
        and "no_reviewed_0B" in summary.get("gaps", [])
        and summary["environment"]["git_sha"] == args.commit
        and summary.get("baseline_0B") == "NOT_USED"
    )
    direct = getattr(args, "direct_inputs_sha256", None)
    graph_round = getattr(args, "graph_round", None)
    series = getattr(args, "w_series", None)
    if series:
        if (
            validated
            and summary.get("round") == f"w-{series}"
            and summary.get("settings", {}).get("sharegpt_sha256") == args.sharegpt_sha256
            and summary.get("w_complete") is True
        ):
            print("W_SERIES=COLLECTED SCOPE=EXPLORATORY", flush=True)
            return 0
        return 1
    if graph_round:
        name, sections = GRAPH_ROUNDS[graph_round]
        job = summary.get("jobs", {}).get(name, {})
        if (
            validated
            and summary.get("round") == graph_round
            and job.get("status") == "PASS"
            and all(job.get(key, {}).get("complete") is True for key in sections)
        ):
            print(graph_round.upper().replace("-", "_") + "=COLLECTED", flush=True)
            return 0
        return 1
    if direct is not None:
        job = summary.get("jobs", {}).get("paired", {})
        depths = job.get("depths", {})
        tokens = job.get("tokenizer", {})
        print("PAIRED", job.get("status"), "ACTIVE", job.get("active_depth", "none"))
        if (
            validated
            and summary.get("round") == "one-pass-direct"
            and summary.get("scope") == "exploratory"
            and job.get("status") == "PASS"
            and tokens.get("source_inputs_sha256") == direct
            and tokens.get("protocol") == "direct_v1"
            and tokens.get("gsm_prepared", 0) > 0
            and all(
                depths.get(key, {}).get("complete") is True
                and depths[key].get("gsm_completed") == tokens["gsm_prepared"]
                and depths[key].get("execution", {}).get("passes") == count
                and depths[key]["execution"].get("restored") is True
                for key, count in (("two_pass", 2), ("one_pass", 1))
            )
        ):
            print("DIRECT=COLLECTED BASELINE_0B=NOT_USED")
            return 0
        return 1
    print("JOBS two_pass={} one_pass={}".format(*statuses))
    expected = getattr(args, "diagnose_inputs_sha256", None)
    if expected is not None:
        job = summary.get("jobs", {}).get("two_pass", {})
        if (
            validated
            and summary.get("round") == "one-pass-diagnose"
            and summary.get("scope") == "diagnostic"
            and statuses == ["PASS", "NOT_RUN"]
            and job.get("tokenizer", {}).get("inputs_sha256") == expected
            and job.get("diagnosis", {}).get("complete") is True
        ):
            print("DIAGNOSTIC=COLLECTED ONE_PASS=NOT_RUN")
            return 0
        return 1
    if (
        validated
        and summary.get("round") == "one-pass-explore"
        and summary.get("scope") == "exploratory"
        and statuses == ["PASS", "PASS"]
    ):
        print("EXPLORATION=COLLECTED BASELINE_0B=NOT_USED")
        return 0
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclusive", action="store_true", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--mount", nargs=2, type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image-config-id", required=True)
    parser.add_argument("--expect-fingerprint", required=True)
    mode = parser.add_mutually_exclusive_group()
    for graph_round in GRAPH_ROUNDS:
        mode.add_argument(
            "--" + graph_round,
            dest="graph_round",
            action="store_const",
            const=graph_round,
            help="compare both graph paths in one engine"
            if graph_round == "aclgraph"
            else f"run only the {graph_round} comparison",
        )
    mode.add_argument("--diagnose-inputs-sha256", help="run only the two-pass diagnostic")
    mode.add_argument("--direct-inputs-sha256", help="run a resident direct-answer pair")
    mode.add_argument("--w-series", choices=("both", "tp8", "dp4"), help="paired W1-W7 matrix")
    parser.add_argument("--sharegpt", type=Path, help="host JSON file on the shared mount")
    parser.add_argument("--sharegpt-sha256", help="original ShareGPT JSON digest")
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    fd = os.open(WORK.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)
    finally:
        os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
