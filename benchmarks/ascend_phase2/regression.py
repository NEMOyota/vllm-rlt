"""Run the corrected delayed-delivery test on both pinned runtimes."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.ascend_phase2.checks import run
from benchmarks.ascend_phase2.plan import BASE, FINAL
from benchmarks.incremental_prefix_hash import git, save

ROOT = Path(__file__).resolve().parents[2]
TEST = Path("tests/test_npu_async.py")
NODE = f"{TEST}::test_npu_delayed_delivery_consumes_device_token_before_host_result"


def regression_check(repo, out, name, command, env, timeout):
    """Overlay just the reviewed test module in a disposable local clone."""
    sha = git(repo, "rev-parse", "HEAD")
    if sha not in (BASE, FINAL):
        raise ValueError(f"unexpected runtime revision: {sha}")
    original = git(repo, "rev-parse", f"{sha}:{TEST}")
    if original != git(ROOT, "rev-parse", f"{BASE}:{TEST}"):
        raise ValueError(f"refusing to replace a different test module at {sha}")
    with tempfile.TemporaryDirectory(prefix="rlt-phase2-regression-") as temp:
        checkout = Path(temp) / "checkout"
        subprocess.run(
            ["git", "clone", "-q", "--shared", "--no-checkout", str(repo.resolve()), str(checkout)],
            check=True,
        )
        git(checkout, "checkout", "-q", "--detach", sha)
        shutil.copyfile(ROOT / TEST, checkout / TEST)
        runtime_env = dict(env, PYTHONPATH=str(checkout))
        row = run(checkout, out, name, command, runtime_env, True, timeout=timeout)
    row.update(
        source_checkout=str(repo.resolve()),
        runtime_sha=sha,
        runtime_tree=git(repo, "rev-parse", f"{sha}:vllm_rlt"),
        test_path=str(TEST),
        frozen_test_blob=original,
        test_sha256=hashlib.sha256((ROOT / TEST).read_bytes()).hexdigest(),
        harness_sha=git(ROOT, "rev-parse", "HEAD"),
        card=env.get("ASCEND_RT_VISIBLE_DEVICES"),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--card", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.card < 0:
        parser.error("--card must be a physical NPU number")
    revisions = [git(repo, "rev-parse", "HEAD") for repo in (args.baseline, args.candidate)]
    if revisions != [BASE, FINAL]:
        parser.error("supply the upstream and candidate worktrees in that order")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.card))
    command = [sys.executable, "-m", "pytest", "-q", "--run-npu", NODE]
    rows = {}
    for arm, repo in (("A", args.baseline), ("B", args.candidate)):
        trace = out / f"delayed-{arm}-steps.jsonl"
        arm_env = dict(env, RLT_PHASE2_DELAYED_TRACE=str(trace))
        row = regression_check(repo, out, f"delayed-{arm}", command, arm_env, timeout=300)
        row["step_trace"] = trace.name if trace.exists() else None
        rows[arm] = row
        save(out / f"delayed-{arm}.json", row)
        print(arm, row["status"], flush=True)
    passed = all(
        r["status"] == "PASS" and r.get("counts", {}).get("PASS") == 1 for r in rows.values()
    )
    save(out / "retest.json", dict(node=NODE, card=args.card, both_passed=passed, rows=rows))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
