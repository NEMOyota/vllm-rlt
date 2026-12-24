"""Build a local-only interactive table with a compact copy of authoritative rows."""

import argparse
import csv
import json
from pathlib import Path
from wplot import METRICS, ARMS
from reduce import read

CONTROL = {
    "short1": "128/128 · C1",
    "short3": "128/128 · C3",
    "short4": "128/128 · C4",
    "short5": "128/128 · C5",
    "short8": "128/128 · C8",
    "prefill1": "4096/128 · C1",
    "prefill4": "4096/128 · C4",
    "prefill8": "4096/128 · C8",
    "decode1": "1024/512 · C1",
    "decode4": "1024/512 · C4",
    "decode8": "1024/512 · C8",
    "mixed": "混合 · C8",
    "paced4": "4 req/s · 上限 C8",
    "paced16": "16 req/s · 上限 C8",
}
M = {
    **METRICS,
    "tps": "输出 tok/s",
    "read_ms": "READ 均值",
    "gap1_p50": "首间隔 P50",
    "gap1_p95": "首间隔 P95",
    "itl_coverage_pct": "ITL 覆盖",
    "rest_tpot_p50": "后续 TPOT P50",
    "requests_s": "请求 / s",
    "util_pct0": "GPU 0 利用率 %",
    "util_pct1": "GPU 1 利用率 %",
    "mem_mib0": "GPU 0 MiB",
    "mem_mib1": "GPU 1 MiB",
}
M.pop("post_ms", None)


def parsed(f):
    if not f.is_file():
        return []

    def transform(v):
        if not v:
            return None
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            return v

    with f.open() as s:
        return [{k: transform(v) for k, v in row.items()} for row in csv.DictReader(s)]


def prepare(root, pro):
    v = read(root / "verification.json")
    cells = {a: {} for a in ARMS}
    windows = {a: {} for a in ARMS}
    for r in parsed(root / "cells.csv"):
        cells[r["arm"]][r["case"]] = {
            k: r.get(k) for k in [*M, "completed", "offered", "failed", "windows"]
        }
    for r in parsed(root / "windows.csv"):
        windows[r["arm"]].setdefault(r["case"], {})[r["round"]] = {
            k: r.get(k) for k in [*M, "failed"]
        }
    combo = dict(
        cells=cells,
        windows=windows,
        verify=v,
        order=[k for k in cells["G"] if k.startswith("W")],
        roles=parsed(root / "resources.csv"),
        metrics=M,
        controls=CONTROL,
        gen=parsed(root / "output-differences.csv"),
        profiles=parsed(pro / "profile-files.csv"),
    )
    return combo


def render(combo, dest):
    template = Path(__file__).with_name("dashboard.html").read_text()
    assert template.count("%%PAYLOAD%%") == 1
    text = (
        json.dumps(combo, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    dest.write_text(template.replace("%%PAYLOAD%%", text))


def build(root, pro, dest):
    data = prepare(root, pro)
    assert data["verify"]["complete"] and data["verify"]["windows"] == 280
    assert all(data["cells"][a][k]["windows"] == 3 for a in ARMS for k in data["order"])
    assert all(data["cells"][a][k]["windows"] == 1 for a in ARMS for k in CONTROL)
    render(data, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("profiles", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.summary, a.profiles, a.dest)
