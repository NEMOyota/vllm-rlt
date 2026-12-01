"""Local/accelerator regression evidence with per-test skip and failure details."""

import os
import shutil
import subprocess
import sys
from xml.etree import ElementTree

from benchmarks.incremental_prefix_hash import save


def run(repo, out, name, cmd, env, junit=False, timeout=None):
    xml = (out / (name + ".xml")).resolve()
    if junit:
        cmd = [*cmd, f"--junitxml={xml}"]
    row = dict(command=cmd, checkout=str(repo), log=name + ".log")
    if not shutil.which(cmd[0], path=env.get("PATH")):
        return dict(row, status="SKIP", reason=f"missing {cmd[0]}")
    with (out / row["log"]).open("w") as log:
        try:
            result = subprocess.run(
                cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return dict(row, status="INCOMPLETE", reason="subprocess timeout")
    row.update(exit=result.returncode, status="PASS" if result.returncode == 0 else "FAIL")
    if junit and xml.exists():
        tests = {}
        for case in ElementTree.parse(xml).iter("testcase"):
            verdict = "PASS"
            for key in ("error", "failure", "skipped"):
                detail = case.find(key)
                if detail is not None:
                    verdict = "SKIP" if key == "skipped" else "FAIL"
                    break
            tests[case.get("classname") + "::" + case.get("name")] = dict(
                status=verdict, reason=detail.get("message", "") if detail is not None else ""
            )
        row.update(
            xml=xml.name,
            tests=tests,
            counts={
                s: sum(t["status"] == s for t in tests.values()) for s in ("PASS", "FAIL", "SKIP")
            },
        )
        if not row["counts"]["PASS"] and not row["counts"]["FAIL"] and result.returncode in (0, 5):
            row["status"] = "SKIP"
    return row


def regression_compare(base, final):
    a, b = (x.get("tests", {}) for x in (base, final))
    rows = {}
    for name, r in b.items():
        if r["status"] != "FAIL":
            continue
        other = a.get(name)
        rows[name] = dict(
            candidate=r,
            upstream=other,
            classification="also_failed_upstream_review_signature"
            if other and other["status"] == "FAIL"
            else "candidate_only"
            if other and other["status"] == "PASS"
            else "unresolved",
        )
    return rows


def host_checks(root, base, out, mode):
    from benchmarks.ascend_phase2.plan import CATEGORIES

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    pytest = [sys.executable, "-m", "pytest", "-q"]
    rows = {}
    if mode == "cpu":
        for name, cmd in (
            ("lint", [sys.executable, "-m", "ruff", "check", "."]),
            ("format", [sys.executable, "-m", "ruff", "format", "--check", "."]),
            ("pre-commit", ["pre-commit", "run", "--all-files"]),
        ):
            rows[name] = run(root, out, name, cmd, env)
        files = sorted(
            {x for group in CATEGORIES.values() for x in group if x.startswith("tests/")}
        )
        rows["targeted"] = run(root, out, "targeted", pytest + files, env, True)
    for name, path in (("upstream", base), ("candidate", root)):
        env["PYTHONPATH"] = str(path)
        if mode == "cuda" and not os.getenv("CUDA_VISIBLE_DEVICES"):
            rows[name] = dict(status="SKIP", reason="no assigned CUDA_VISIBLE_DEVICES")
        else:
            opts = ["-m", "gpu", "--run-gpu"] if mode == "cuda" else []
            rows[name] = run(path, out, name, pytest + opts, env, True)
    data = dict(rows=rows, comparison=regression_compare(rows["upstream"], rows["candidate"]))
    save(out / "checks.json", data)
    return data
