"""Index raw qualification files without duplicating model state dumps."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument(
        "checkpoint", type=Path, help="directory previously created by export_results.py"
    )
    p.add_argument(
        "report", type=Path, help="qualification reports, manifest, matrix and paired evidence"
    )
    a = p.parse_args()
    base = a.checkpoint
    if (base / "SHA256SUMS").exists():
        p.error("use an unsealed checkpoint")
    import csv

    with (a.report / "QUALIFICATION-MATRIX.csv").open() as f:
        matrix = list(csv.DictReader(f))
    allrows = json.loads((base / "attempts.json").read_text())
    manifest = json.loads((a.report / "QUALIFICATION-MANIFEST.json").read_text())
    for n in range(1, 8):
        eid = f"EXP{n:02d}"
        directory = base / eid
        directory.mkdir(exist_ok=True)
        cases = [row for row in matrix if row["case"].startswith(eid)]
        attempts = [row for row in allrows if str(row["experiment"]).zfill(2) == eid[3:]]
        write(directory / "test-plan.json", cases)
        write(directory / "results.json", dict(gates=cases, attempts=attempts))
        write(
            directory / "environment.json",
            dict(
                candidate=manifest["candidate"],
                vllm=manifest["vllm"],
                model=manifest["model"],
                checkpoint=manifest["checkpoint"],
                hardware=manifest["hardware"],
                sm86_image=manifest["sm86_image"],
            ),
        )
        request, execution, configs, resources, logs = [], [], [], [], []

        def entry(src, digest):
            return dict(path=str(src.relative_to(a.raw)), bytes=src.stat().st_size, sha256=digest)

        for row in attempts:
            out = directory / row["case"] / row["attempt"]
            hashes = out / "raw-SHA256SUMS"
            if not hashes.is_file():
                continue
            for line in hashes.read_text().splitlines():
                digest, rel = line.split(" ", 1)
                src = Path(row["raw"]) / rel
                if src.name == "argv.json":
                    target = configs
                elif src.name in ("ranks.json", "drain.jsonl") or src.suffix == ".metrics":
                    target = resources
                elif src.name == "engine.log":
                    target = logs
                elif src.suffix == ".jsonl":
                    target = (
                        execution
                        if any(x in src.name for x in ("receipt", "submit", "preempt.jsonl"))
                        else request
                    )
                elif src.suffix == ".json" and rel.startswith("data/"):
                    target = execution
                else:
                    continue
                target.append(entry(src, digest))
        if n == 4:
            fault_index = []
            for d in sorted(a.raw.glob("fail-stop.*")):
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        rec = entry(f, sha(f))
                        fault_index.append(rec)
                        if f.name == "engine.log" or f.name == "supervisor.log":
                            logs.append(rec)
                        if f.name == "job.json":
                            configs.append(rec)
                        if f.name in ("effective-config.json", "timeline.json"):
                            resources.append(rec)
                        if f.name.startswith("fault-"):
                            execution.append(rec)
            write(directory / "fault-raw-index.json", fault_index)
        if n == 7:
            for f in sorted((a.report / "evidence/cpu").glob("*.log")):
                logs.append(
                    dict(
                        path="report/evidence/cpu/" + f.name, bytes=f.stat().st_size, sha256=sha(f)
                    )
                )
        for name, items in [("request-trace", request), ("execution-trace", execution)]:
            (directory / (name + ".jsonl")).write_text("".join(json.dumps(x) + "\n" for x in items))
        write(directory / "configuration.json", configs)
        write(directory / "resources.json", resources)
        write(directory / "combined-log-index.json", logs)
        # These streams belong to the archive verification. The original workers
        # combined stdout/stderr at capture time; their full streams stay at source.
        with (
            (directory / "stdout.log").open("wb") as stdout,
            (directory / "stderr.log").open("wb") as stderr,
        ):
            for rec in logs:
                origin = base if rec["path"].startswith("report/") else a.raw
                subprocess.run(
                    ["sha256sum", "--check", "-"],
                    input=f"{rec['sha256']}  {rec['path']}\n".encode(),
                    cwd=origin,
                    stdout=stdout,
                    stderr=stderr,
                    check=True,
                )
        write(directory / "assertions.json", cases)
        attachments = [
            q for q in (a.report / "evidence").glob("*.json") if q.name.startswith(f"{eid}-")
        ]
        write(
            directory / "comparison.json",
            [dict(path="report/evidence/" + f.name, sha256=sha(f)) for f in sorted(attachments)],
        )
        (directory / "REPORT.md").write_text(
            "# "
            + eid
            + "\n\n"
            + "\n".join(
                f"* {r['case']} ({r['platform']}), **{r['status']}**. {r['scope']}" for r in cases
            )
            + "\n\nIndices refer to original files. stdout.log and stderr.log record the archive's "
            "hash verification of the indexed logs. GPU workers captured stdout and stderr "
            "in a single original stream. Empty indices have no evidence.\n"
        )
    # Includes per-attempt checksums, the report tree and all compact observations.
    files = sorted(f for f in base.rglob("*") if f.is_file())
    (base / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.relative_to(base)}\n" for f in files))


if __name__ == "__main__":
    main()
