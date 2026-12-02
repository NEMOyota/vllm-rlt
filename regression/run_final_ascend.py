#!/usr/bin/env python3
"""Run the frozen PR's 29 selected tests on one assigned Ascend chip."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = "https://github.com/NEMOyota/vllm-rlt.git"
PR = "145e71fdae0d156712cbac1233d0b6feceec83fa"
TREE = "2b875dc5ab18b28e55c1b1c495c0457bf77d9b2d"
EVIDENCE = "00340f2168df8804836d0477bd70a9828c7e5f5c"
LIST = "regression/selected-npu-tests.txt"
LIST_HASH = "666fa05e676f4207b294912f3bda9d853f90640d878de8177f8582bb993953f7"
FILES = {
    "tests/test_ascend_varlen_prefill.py": 17,
    "tests/test_ascend_prefix_cache_contract.py": 6,
    "tests/test_ascend_kv.py": 4,
    "tests/test_ascend_serving.py": 2,
}
WEIGHTS = {
    "model.safetensors": "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af",
    "config.json": "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temp.replace(file)


def sha256(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def node_list():
    sibling = Path(__file__).resolve().with_name("selected-npu-tests.txt")
    if sibling.is_file():
        data = sibling.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/NEMOyota/vllm-rlt/{EVIDENCE}/{LIST}"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != LIST_HASH:
        raise ValueError("archived selection SHA-256 mismatch")
    nodes = [line for line in data.decode().splitlines() if line.startswith("tests/")]
    if len(set(nodes)) != 29 or Counter(n.split("::")[0] for n in nodes) != FILES:
        raise ValueError("selection does not match the 17/6/4/2 file breakdown")
    return nodes


def run_logged(command, checkout, log, env):
    # Stream both outputs to the terminal and preserve pytest's own return code.
    with (
        log.open("wb") as out,
        subprocess.Popen(
            command,
            cwd=checkout,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child,
    ):
        for line in child.stdout:
            out.write(line)
            out.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        return child.wait()


def npu_identity():
    # Called in a fresh process with the exact environment and checkout used for pytest.
    import torch
    import torch_npu
    import vllm_rlt
    from torch_npu.utils.collect_env import get_cann_version

    info = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "cann": str(get_cann_version()),
        "runtime_module": str(Path(vllm_rlt.__file__).resolve()),
        "visible_count": torch.npu.device_count(),
    }
    if info["visible_count"] == 1:
        torch.npu.set_device(0)
        info.update(
            process_device=torch.npu.current_device(),
            chip=torch.npu.get_device_name(0),
            matmul_allow_hf32=torch.npu.matmul.allow_hf32,
        )
    return info


def junit_results(xml, nodes):
    root = ET.parse(xml).getroot()
    # pytest xunit2 may omit the file attribute. These four files have module-level tests.
    expected = {}
    for node in nodes:
        file, name = node.split("::", 1)
        expected[(file[:-3].replace("/", "."), name)] = node
    counts = dict(passed=0, failed=0, errors=0, skipped=0)
    observed, details = [], []
    for case in root.iter("testcase"):
        cls, name = case.get("classname", ""), case.get("name", "")
        node = expected.get((cls, name), f"{cls}::{name}")
        observed.append(node)
        for tag, key in [
            ("error", "errors"),
            ("failure", "failed"),
            ("skipped", "skipped"),
        ]:
            elem = case.find(tag)
            if elem is not None:
                counts[key] += 1
                details.append(
                    {
                        "nodeid": node,
                        "outcome": key,
                        "type": elem.get("type"),
                        "message": elem.get("message"),
                        "detail": elem.text or "",
                    }
                )
                break
        else:
            counts["passed"] += 1
    seen = Counter(observed)
    return {
        **counts,
        "junit_cases": len(observed),
        "reported_selected": len(set(nodes) & set(seen)),
        "missing": [n for n in nodes if n not in seen],
        "unexpected": sorted(set(seen) - set(nodes)),
        "duplicate": [n for n, count in seen.items() if count > 1],
        "failed_skipped_details": details,
    }


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("910B3", "910B4"))
    parser.add_argument(
        "--card", required=True, type=int, help="assigned physical NPU number"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=os.getenv("VLLM_RLT_OURO_CHECKPOINT")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("final-npu-regression"),
        help="output parent (a new device subdirectory is created)",
    )
    parser.add_argument(
        "--repo", type=Path, help="optional local repository containing the PR SHA"
    )
    args = parser.parse_args()
    if args.card < 0 or args.checkpoint is None:
        parser.error(
            "supply an assigned nonnegative --card and --checkpoint or VLLM_RLT_OURO_CHECKPOINT"
        )
    return args


def main():
    args = arguments()
    out = args.out.resolve() / args.device
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        sys.exit(f"Results already exist at {out}. Choose a fresh --out parent.")
    (out / "serving").mkdir()
    clock = time.monotonic()
    manifest = {
        "start_utc": utc(),
        "requested_device": args.device,
        "assigned_physical_card": args.card,
        "expected_commit": PR,
        "expected_tree": TREE,
        "selection_revision": EVIDENCE,
        "selection_file": LIST,
        "selection_sha256": LIST_HASH,
        "runner_sha256": sha256(Path(__file__)),
        "python": platform.python_version(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": {},
        "collection_exit_code": None,
        "pytest_exit_code": None,
    }
    summary = dict(
        device=args.device,
        planned=29,
        collected=None,
        passed=None,
        failed=None,
        errors=None,
        skipped=None,
        verdict="INCOMPLETE",
        failed_skipped_details=[],
    )
    rc = 2
    try:
        nodes = node_list()
        manifest["nodeids"] = nodes
        (out / "selected-nodeids.txt").write_text("\n".join(nodes) + "\n")
        runtime = [sys.executable, "-m", "pytest", "--run-npu"]
        collect = [*runtime, "--collect-only", "-q", "--color=no", *nodes]
        run = [
            *runtime,
            "-v",
            "-ra",
            "--tb=long",
            f"--junitxml={out / 'junit.xml'}",
            *nodes,
        ]
        manifest.update(collection_command=collect, test_command=run)
        previous = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
        manifest["prior_visible_devices"] = previous
        if (
            previous
            and re.fullmatch(r"\d+(\s*,\s*\d+)*", previous)
            and str(args.card) not in {item.strip() for item in previous.split(",")}
        ):
            raise ValueError(
                f"card {args.card} is outside the inherited device assignment"
            )
        settings = {
            "ASCEND_RT_VISIBLE_DEVICES": str(args.card),
            "VLLM_RLT_OURO_CHECKPOINT": str(args.checkpoint.resolve()),
            "VLLM_RLT_ASCEND_RESULTS": str(out / "serving"),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        manifest["test_environment"] = settings
        env = {**os.environ, **settings}
        # Use only the pinned pytest invocation; inherited options could filter or stop the run.
        manifest["inherited_pytest_addopts_present"] = bool(
            env.pop("PYTEST_ADDOPTS", "")
        )
        with tempfile.TemporaryDirectory(prefix="rlt-final-pr-") as tmp:
            co = Path(tmp).resolve()
            source = str(args.repo.resolve()) if args.repo else REPO
            git(co, "init", "-q")
            git(co, "fetch", "-q", "--no-tags", "--depth=1", source, PR)
            git(co, "checkout", "-q", "--detach", "FETCH_HEAD")
            manifest.update(
                tested_commit=git(co, "rev-parse", "HEAD"),
                git_tree=git(co, "rev-parse", "HEAD^{tree}"),
                git_status_before=git(co, "status", "--porcelain"),
            )
            if (
                manifest["tested_commit"],
                manifest["git_tree"],
                manifest["git_status_before"],
            ) != (PR, TREE, ""):
                raise ValueError("checkout identity or cleanliness mismatch")
            env["PYTHONPATH"] = str(co) + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
            probe_file = out / "device.json"
            code = run_logged(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--probe-device",
                    str(probe_file),
                ],
                co,
                out / "preflight.log",
                env,
            )
            if code:
                raise RuntimeError("device/software probe failed; see preflight.log")
            identity = json.loads(probe_file.read_text())
            manifest["identity"] = identity
            if not Path(identity["runtime_module"]).is_relative_to(co):
                raise ValueError("Python imported vllm_rlt from a different checkout")
            if identity["visible_count"] != 1 or identity.get("process_device") != 0:
                raise RuntimeError(
                    "expected exactly one visible NPU mapped to process device 0"
                )
            if args.device not in str(identity["chip"]).upper():
                raise ValueError(
                    f"requested {args.device}, torch_npu reports {identity['chip']}"
                )
            if identity["matmul_allow_hf32"] is not False:
                raise ValueError(
                    "matmul.allow_hf32 differs from the recorded False baseline"
                )
            for file, expected in WEIGHTS.items():
                actual = sha256(args.checkpoint / file)
                manifest["checkpoint_sha256"][file] = actual
                if actual != expected:
                    raise ValueError(f"{file} SHA-256 mismatch")
            save(out / "manifest.json", manifest)
            code = run_logged(collect, co, out / "collection.log", env)
            manifest["collection_exit_code"] = code
            collected = [
                line
                for line in (out / "collection.log")
                .read_text(errors="replace")
                .splitlines()
                if line.startswith("tests/")
            ]
            summary.update(
                collected=len(collected),
                collection_matches=Counter(nodes) == Counter(collected),
            )
            if code or not summary["collection_matches"]:
                raise RuntimeError(
                    "collection failed or returned different node IDs; see collection.log"
                )
            manifest["pytest_start_utc"] = utc()
            save(out / "manifest.json", manifest)
            started = time.monotonic()
            code = run_logged(run, co, out / "pytest.log", env)
            summary["pytest_duration_s"] = time.monotonic() - started
            manifest.update(
                pytest_exit_code=code,
                pytest_duration_s=summary["pytest_duration_s"],
                pytest_end_utc=utc(),
                git_status_after=git(co, "status", "--porcelain"),
            )
            summary["pytest_exit_code"] = code
            summary.update(junit_results(out / "junit.xml", nodes))
            coverage_ok = not any(
                summary[k] for k in ("missing", "unexpected", "duplicate")
            )
            summary["junit_matches_selection"] = coverage_ok
            if summary["failed"] or summary["errors"]:
                summary["verdict"] = "FAIL"
            elif coverage_ok and code == 0 and not manifest["git_status_after"]:
                if summary["passed"] == 29:
                    summary["verdict"] = "PASS"
                elif summary["skipped"]:
                    summary["verdict"] = "SKIP"
            rc = code if code > 0 else int(summary["verdict"] != "PASS")
    except (Exception, KeyboardInterrupt) as exc:
        summary["incomplete_reason"] = f"{type(exc).__name__}: {exc}"
        with (out / "runner-error.log").open("w") as log:
            traceback.print_exc(file=log)
        print(summary["incomplete_reason"], file=sys.stderr)
    finally:
        manifest.update(end_utc=utc(), duration_s=time.monotonic() - clock)
        summary.update(
            duration_s=manifest["duration_s"],
            pytest_exit_code=manifest["pytest_exit_code"],
        )
        save(out / "manifest.json", manifest)
        save(out / "summary.json", summary)
        print(f"{args.device}: {summary['verdict']} | {out / 'summary.json'}")
    return rc


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-device":
        save(Path(sys.argv[2]), npu_identity())
    else:
        sys.exit(main())
