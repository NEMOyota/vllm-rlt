"""Reproduce selected H100 jobs against immutable A, C, or the reviewed J source tree."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
matrix = json.loads((root / "h100/matrix.json").read_text())
versions = json.loads((root / "versions.json").read_text())
jobs = {
    x["name"]: x
    for x in matrix["orders"]
    if x["arm"] in ("A", "C", "J") and x["test"] in ("route", "profile", "formal")
}


def prepare(repo, folder, arm):
    pin = matrix["source"][arm]
    commit = versions["reviewed_head"] if arm == "J" else pin["commit"]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo.resolve()), *args])

    folder.mkdir()
    archive = git("archive", commit, "vllm_rlt", "pyproject.toml")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(folder, filter="data")
    digest = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            digest.update(
                str(f.relative_to(folder)).encode()
                + b"\0"
                + hashlib.sha256(f.read_bytes()).digest()
            )
    if digest.hexdigest() != pin["digest"]:
        raise ValueError(f"Source snapshot differs for {arm}: {commit}")
    info = dict(pin, commit=commit, tree=git("rev-parse", commit + "^{tree}").decode().strip())
    (folder / "REVISION.json").write_text(json.dumps(info, indent=2) + "\n")
    print(arm, commit, "snapshot SHA256", digest.hexdigest(), flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("repo", type=Path)
    args.add_argument("destination", type=Path, help="new output directory outside the checkout")
    args.add_argument("jobs", nargs="+", choices=jobs)
    args.add_argument(
        "--run", action="store_true", help="start servers, otherwise verify snapshots and CLI only"
    )
    opts = args.parse_args()
    dest = opts.destination.resolve()
    if any(dest.is_relative_to(d) for d in (root, opts.repo.resolve())):
        args.error("Use a separate scratch directory")
    dest.mkdir(parents=True)
    for name in opts.jobs:
        job = jobs[name]
        arm = job["arm"]
        source = dest / ("src-" + arm)
        if not source.exists():
            prepare(opts.repo, source, arm)
        out = dest / name
        out.mkdir()
        env = dict(os.environ, BENCH_OUT=str(out), BENCH_SRC=str(source), AUDIT="0")
        env.pop("CAP640", None)
        if job["audit"]:
            env.update(CAP640="1", AUDIT="1")
        cmd = [
            sys.executable,
            "-B",
            str(here / "kit/bench292ext.py"),
            name,
            arm,
            "h100",
            job["grid"],
            job["test"] if opts.run else "dry",
            str(job["nruns"]),
            ",".join(job["work"]),
        ]
        print("Running" if opts.run else "Checking", name, flush=True)
        subprocess.run(cmd, cwd=dest, env=env, check=True)


if __name__ == "__main__":
    main()
