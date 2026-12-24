"""Compare the optional broader Mypy run after mapping unchanged source lines."""

import difflib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1] / "checks/cpu"
repo = Path(sys.argv[1])
head, tree, main = (root / "identity").read_text().splitlines()
path = "vllm_rlt/worker/cuda_graph.py"


def lines(rev):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", rev + ":" + path], text=True
    ).splitlines()


pairs = difflib.SequenceMatcher(a=lines(main), b=lines(head), autojunk=False)
mapping = {
    s.a + 1 + j: s.b + 1 + j for s in pairs.get_matching_blocks() for j in range(s.size)
}


def errors(label):
    rows = []
    for s in (root / ("extra-" + label + "-mypy.log")).read_text().splitlines():
        if s.startswith("Found "):
            continue
        p, n, msg = s.split(":", 2)
        assert p == path
        rows.append((mapping[int(n)] if label == "main" else int(n), msg))
    return sorted(rows)


a, b = errors("main"), errors("head")
assert a == b and len(a) == 26
print(f"Same {len(a)} messages on unchanged lines of {path} across {main} and {head}")
