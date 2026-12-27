"""Materialize pinned sources without switching the user's working branch."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path

from .matrix import DEFAULT_SIZES, TENSOR_ONLY, TESTS, engine_options, tensor_command

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = json.loads((HERE / "pins.json").read_text())


def checkout(topic: str, directory: Path) -> Path:
    """Use an already fetched commit or fetch only the requested topic."""
    sha = PINS[topic]
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Invalid experiment pin")

    def git(*args, check=True):
        return sp.run(
            ["git", *args], cwd=ROOT, check=check, timeout=240, capture_output=True, text=True
        )

    if git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode:
        git("fetch", "--no-tags", "--depth=1", "origin", sha)
    if git("rev-parse", "--verify", f"{sha}^{{commit}}").stdout.strip() != sha:
        raise ValueError("Mismatched experiment pin")
    destination = directory / "src"
    destination.mkdir()
    archive = directory / "src.tar"
    git("archive", "--format=tar", "-o", str(archive.resolve()), sha)
    sp.run(["tar", "-xf", str(archive), "-C", str(destination)], check=True, timeout=240)
    archive.unlink()
    return destination


def metadata(folder: Path, topic: str, **fields):
    record = {"topic": topic, "sha": PINS[topic], **fields}
    (folder / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def cpu_case(topic: str, path: Path) -> dict:
    source = checkout(topic, path)
    env = dict(
        os.environ,
        VLLM_PLUGINS="",
        CUDA_VISIBLE_DEVICES="",
        VLLM_TARGET_DEVICE="cpu",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    paths = [
        str(source),
        *(
            p
            for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if p and Path(p).resolve() != ROOT
        ),
    ]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    commands = [["-m", "pytest", "-q", *TESTS[topic]]]
    if topic in TENSOR_ONLY:
        commands.append(tensor_command(topic, False))
    if topic in {"draft", "depth"}:
        module = "glm_depth_probe" if topic == "draft" else "glm_dynamic_depth"
        commands.append(["-m", "benchmarks." + module])
    codes = []
    with (path / "case.log").open("w") as log:
        for args in commands:
            print("python", *args, file=log, flush=True)
            result = sp.run(
                [sys.executable, *args], cwd=source, env=env, stdout=log, stderr=sp.STDOUT
            )
            codes.append(result.returncode)
    content = (path / "case.log").read_text(errors="replace")
    found = re.findall(r"(\d+) passed\b", content)
    passed = int(found[-1]) if found else 0
    return metadata(
        path,
        topic,
        scope="cpu",
        passed=passed,
        exits=codes,
        result="PASS" if passed and not any(codes) else "INCOMPLETE",
    )


def cpu(topics: list[str], out: Path) -> int:
    rows = []
    for topic in topics:
        path = out / topic
        path.mkdir()
        try:
            row = cpu_case(topic, path)
        except Exception as exc:
            import traceback

            (path / "error.log").write_text(traceback.format_exc())
            row = metadata(path, topic, result="INCOMPLETE", error=type(exc).__name__)
        rows.append(row)
        print(json.dumps(row), flush=True)
        (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    return int(any(row["result"] != "PASS" for row in rows))


def prepare(topic: str, control: bool, out: Path, sizes, headroom_mib: int):
    tensor = topic in TENSOR_ONLY
    if tensor and (control or tuple(sizes) != DEFAULT_SIZES or headroom_mib):
        raise ValueError("Tensor tests do not take engine options")
    options = (
        None
        if tensor
        else engine_options(topic, control=control, sizes=sizes, headroom_mib=headroom_mib)
    )
    checkout(topic, out)
    launcher = out / "glm54_opt"
    launcher.mkdir()
    for file in ("__init__.py", "matrix.py", "npu.py", "worker.py", "evidence.py"):
        shutil.copyfile(HERE / file, launcher / file)
    return metadata(
        out, topic, scope="synthetic" if tensor else "tp8", control=control, options=options
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    cp = commands.add_parser("cpu")
    cp.add_argument("topics", nargs="*")
    cp.add_argument("--out", type=Path, help="Parent directory for a fresh results folder")
    for name in ("prepare", "npu"):
        p = commands.add_parser(name)
        p.add_argument("topic", choices=TESTS)
        p.add_argument("--control", action="store_true")
        p.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
        p.add_argument("--headroom-mib", type=int, default=0)
        p.add_argument("--out", type=Path, help="Parent directory for a fresh results folder")
        if name == "npu":
            p.add_argument("--exclusive", action="store_true", required=True)
            p.add_argument("--container", required=True)
            p.add_argument("--mount", nargs=2, type=Path, required=True, metavar=("HOST", "GUEST"))
            p.add_argument("--model", help="Container path to local weights")
    args = parser.parse_args()
    if args.action == "list":
        for topic, sha in PINS.items():
            print(topic, sha, "synthetic" if topic in TENSOR_ONLY else "tp8")
        return 0
    if args.action == "cpu":
        topics = args.topics or list(TESTS)
        if len(set(topics)) != len(topics) or set(topics) - TESTS.keys():
            parser.error("Use distinct topics from the list command")
    if args.action == "npu":
        if args.topic not in TENSOR_ONLY and not args.model:
            parser.error("This TP8 probe requires --model")
        args.out = args.out or args.mount[0] / "glm54_work"
        if not args.out.resolve().is_relative_to(args.mount[0].resolve()):
            parser.error("Use a work directory under the shared mount")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="glm-opt.", dir=args.out)).resolve()
    print("WORK", out, flush=True)
    if args.action == "cpu":
        return cpu(topics, out)
    record = prepare(args.topic, args.control, out, args.sizes, args.headroom_mib)
    if args.action == "prepare":
        print(json.dumps(record))
        return 0
    from .host import launch

    return launch(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
