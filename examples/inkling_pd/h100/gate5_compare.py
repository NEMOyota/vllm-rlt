"""Compare matched V2 Gate 5 windows, preserving failures and missing evidence."""

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qualification import atomic, identity, jobs, read, valid


def gpu_window(folder, session):
    if not (folder / "wall-clock.json").exists() or not (session / "gpu.csv").exists():
        return {}
    bounds = read(folder / "wall-clock.json")
    zone = timezone(timedelta(seconds=bounds["utc_offset_s"]))
    samples = {}
    with (session / "gpu.csv").open() as f:
        for row in csv.reader(f):
            if len(row) != 5 or not row[0][:1].isdigit():
                continue
            ts = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)
            if not bounds["start_ns"] <= ts.timestamp() * 1e9 <= bounds["end_ns"]:
                continue
            _, gpu, util, memory, _ = (v.strip() for v in row)
            if util == "[N/A]" or memory == "[N/A]":
                continue
            samples.setdefault(gpu, []).append((float(util.split()[0]), float(memory.split()[0])))
    return {
        gpu: dict(
            n=len(rows),
            mean_utilization_pct=sum(u for u, _ in rows) / len(rows),
            peak_memory_mib=max(m for _, m in rows),
        )
        for gpu, rows in samples.items()
    }


def write_report(out):
    from qualification_cases import sha

    planned = jobs("gate5", "Core")
    if read(out / "gate5-plan.json") != planned:
        raise ValueError("requires the 168-window Core V2 plan")
    ledger = read(out / "gate5.json")
    reference = out / "gate5-reference.json"
    if reference.exists():
        ledger.update(read(reference))
    sessions = {}
    windows = {}
    manifests = {}
    conditions = {}
    for job in [*planned, *jobs("gate5-reference", "Core")]:
        k = identity(job)
        condition = (job["budget"], job["shape"], job["c"], job["rep"])
        conditions.setdefault(condition, {})[job["arm"]] = k
        row = ledger.get(k)
        info = windows[k] = dict(job=job, status="NOT_RUN")
        if not row:
            continue
        folder = Path(row["folder"])
        info.update(status=row["status"], folder=str(folder))
        if row.get("scope") != "hardware":
            info["status"] = "MOCK"
            continue
        if info["status"] == "PASS" and not valid(row, sessions):
            info["status"] = "INVALID_EVIDENCE"
            continue
        summary = folder / "summary.json"
        if not summary.exists() or sha(summary) != row["artifacts"].get("summary.json"):
            continue
        info["metrics"] = read(summary)
        request_file = folder / "requests.jsonl"
        if not request_file.exists() or sha(request_file) != row["artifacts"].get("requests.jsonl"):
            continue
        with request_file.open() as f:
            plan = json.loads(next(f))
        manifests[k] = {
            field: plan[field] for field in ("requests", "seed", "rate", "mode", "workers")
        }
        session = Path(row["session"])
        info["gpu"] = gpu_window(folder, session)
        info["capacity"] = {f.name: read(f) for f in sorted(session.glob("*-resources.json"))}
    pairs = []
    lines = [
        "# Gate 5 Core V2",
        "",
        "Completed output tokens/s. Each ratio is right / left for the same request plan.",
        "A is the single-GPU reference.",
        "",
        "| Budget / load / C / rep | A | B | C | D | E | C/B | D/C | E/D | D/B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, arms in conditions.items():
        rates = {}
        cells = [" / ".join(map(str, condition))]
        for arm in "ABCDE":
            k = arms[arm]
            info = windows[k]
            if info["status"] == "PASS" and k in manifests and info["metrics"]["failures"] == 0:
                rates[arm] = info["metrics"]["completed_output_tokens_s"]
                cells.append(f"{rates[arm]:.2f}")
            else:
                failures = info.get("metrics", {}).get("failures")
                cells.append(info["status"] + (f" ({failures} failed)" if failures else ""))
        for left, right in ("BC", "CD", "DE", "BD"):
            lk, rk = arms[left], arms[right]
            matched = left in rates and right in rates and manifests[lk] == manifests[rk]
            ratio = rates[right] / rates[left] if matched and rates[left] > 0 else None
            pairs.append(dict(left=lk, right=rk, right_over_left=ratio))
            cells.append(f"{ratio:.3f}" if ratio is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")
    atomic(out / "gate5-comparison.json", dict(windows=windows, paired_throughput=pairs))
    (out / "gate5-comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write_report(parser.parse_args().out)
