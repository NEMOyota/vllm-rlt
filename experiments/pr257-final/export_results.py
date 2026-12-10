"""Export compact evidence from the archived run. Never rewrite a raw attempt."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from case_summary import summarize


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    allrows = []
    for attempt in sorted((a.root / "runs").glob("*/*")):
        if not attempt.is_dir():
            continue
        case = attempt.parent.name
        kind = case.split("-tp")[0]
        exp = {
            "width": "01",
            "natural": "02",
            "forced": "03",
            "cancel-free": "03",
            "cancel": "03",
            "async-cancel": "05",
            "prefix": "06",
            "prefix-physical": "06",
            "tp1": "06",
            "depth": "06",
        }[kind]
        if kind == "width" and "-C-" not in case:
            exp = "06"
        dest = a.out / f"EXP{exp}" / case / attempt.name
        dest.mkdir(parents=True)
        data = attempt / "data"
        row = dict(experiment=exp, case=case, attempt=attempt.name, raw=str(attempt))
        if not (attempt / "engine.log").exists():
            row["status"] = "NOT_RUN"
            row["note"] = "Attempt still open; final log not sealed."
            allrows.append(row)
            continue
        inputs = [f for f in sorted(attempt.rglob("*")) if f.is_file() and not f.is_symlink()]
        with (dest / "raw-SHA256SUMS").open("w") as hashes:
            for f in inputs:
                print(digest(f), str(f.relative_to(attempt)), file=hashes)
        save(dest / "configuration.json", json.loads((attempt / "argv.json").read_text()))
        if (data / "ranks.json").exists():
            save(dest / "resources.json", json.loads((data / "ranks.json").read_text()))
        try:
            result = summarize(data)
            save(dest / "comparison.json", result)
            if kind == "width" and "-C-" in case:
                row.update(
                    status="PASS",
                    note="Rank-agreed 3/5/6/7 decode-path smoke; numerical comparison pending.",
                )
            elif kind == "natural":
                row.update(
                    status="BLOCKED",
                    note=f"{len(result['victims'])} evictions; needs matched recovery evidence.",
                )
            elif kind == "forced":
                diffs = [(x["temp"], x["first_difference"]) for x in result["free"]]
                bad = any(any(i is not None for i in r) for _, r in diffs)
                row.update(
                    status="FAIL" if bad else "BLOCKED",
                    note="Strict free-generation first differences " + str(diffs),
                )
            elif kind == "cancel-free":
                bad = any(i is not None for i in result["first_difference"])
                row.update(status="FAIL" if bad else "BLOCKED", note=str(result))
            else:
                row.update(
                    status="BLOCKED",
                    note="Observation complete; comparison to reference or reuse proof required.",
                )
        except (ValueError, KeyError, FileNotFoundError, IndexError) as exc:
            row.update(status="BLOCKED", note=str(exc))
            lines = (attempt / "engine.log").read_text(errors="replace").splitlines()
            errors = [line for line in lines if "ValueError:" in line or "RuntimeError:" in line]
            if errors:
                (dest / "startup-error.txt").write_text("\n".join(errors[-8:]) + "\n")
        save(dest / "results.json", row)
        allrows.append(row)
    with (a.out / "executed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "case", "attempt", "status", "note", "raw"])
        w.writeheader()
        w.writerows(allrows)
    save(a.out / "attempts.json", allrows)


if __name__ == "__main__":
    main()
