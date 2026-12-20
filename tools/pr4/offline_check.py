"""Verify a copied archive without rewriting the published per-window evidence.

vLLM records absolute paths. Rebuild the original dataset path only after
checking the bytes of the local compact corpus. All other arguments stay
exact. Only small result tables are rewritten, in a temporary directory.
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def check(path: Path):
    root = path.resolve()
    sys.path.insert(0, str(root / "h100"))
    import audit
    import community

    sources = {
        name: sha
        for sha, name in [
            line.split(maxsplit=1) for line in (root / "SHA256SUMS").read_text().splitlines()
        ]
    }
    for name, sha in sources.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Hash mismatch {name}")
    dest = root / "runs"
    old = community.arguments

    def original_argv(key, url, model, arm, rep, out):
        args = old(key, url, model, arm, rep, out)
        if "--dataset-path" in args:
            pos = args.index("--dataset-path") + 1
            assert Path(args[pos]) == root / "inputs/ShareGPT-W67-Inkling/sharegpt-seed0.json"
            args[pos] = "/opt/tp-series/inputs/ShareGPT-W67-Inkling/sharegpt-seed0.json"
        return args

    community.arguments = original_argv
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for sub in dest.iterdir():
            if sub.is_dir() or sub.name in ("plan.json", "topology.txt", "gpu.csv"):
                (tmp / sub.name).symlink_to(sub)
        audit.verify(tmp)
        for p in tmp.glob("*.csv"):
            if p.is_symlink():
                continue
            assert rows(p) == rows(dest / p.name), p.name
        assert json.loads((tmp / "verification.json").read_text()) == json.loads(
            (dest / "verification.json").read_text()
        )
    print("Archived service configurations, raw outputs and derived tables verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extraction_root", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    check(args.extraction_root)
