"""Recompute the main matrix from the unprofiled measurement windows."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
WAVES = ("mixed8", "azure8", "azure16", "azure32", "azure64",
         "dynamic16", "dynamic32", "dynamic64", "dynamic128")


def main():
    output = []
    for tp in (2, 4):
        with (ROOT / f"tp{tp}-windows.csv").open() as f:
            windows = list(csv.DictReader(f))
        assert len(windows) == 216
        assert sum(int(r["requests"]) for r in windows) == 8832
        assert sum(int(r["output_tokens"]) for r in windows) == 316936
        assert all(int(r["failed"]) == 0 for r in windows)
        cells = []
        for budget in ("memory", "fixed"):
            for wave in WAVES:
                cell = dict(tp=tp, budget=budget, wave=wave)
                workload = set()
                for arm in "ABCD":
                    rows = [r for r in windows if r["wave"] == wave
                            and r["arm"] == arm and r["budget"] == budget]
                    assert sorted(r["round"] for r in rows) == ["0", "1", "2"]
                    workload.update((r["round"], r["requests"], r["output_tokens"]) for r in rows)
                    cell[arm] = median(float(r["output_tok_s"]) for r in rows)
                assert len(workload) == 3
                for arm in "ABD":
                    cell[f"C/{arm}"] = cell["C"] / cell[arm]
                cells.append(cell)
        output.extend(cells)
        print(f"TP{tp}: {sum(c['C/A'] > 1 for c in cells)}/18 faster than A")
        for key in ("C/A", "C/B", "C/D"):
            print(key, round(median(c[key] for c in cells), 6))
        checks = json.loads((ROOT / f"tp{tp}-checks.json").read_text())
        required = [c for c in checks if c["required"]]
        assert all(not c["missing"] and not c["different"] for c in required)
        print(len(required), "required checks,", sum(c["count"] for c in required), "entries")
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
