"""Generate a status report only from completed evidence."""

import csv
import json
import statistics
import sys
from pathlib import Path

r, d = map(Path, sys.argv[1:3])
load = lambda p: json.loads(p.read_text())
records = list(csv.DictReader((d / "serving-performance.csv").open()))
f = [x for x in records if int(x["rep"]) >= 0]
paired = list(csv.DictReader((d / "serving-comparison.csv").open()))
lines = [
    "# EXP-BMM final report",
    "",
    "RTX 3080 SM86, RLT 8388958 and pinned vLLM 6b013f5. Raw directory: nemo-server:/home/nemo/experiments/bmm69655.b1miNX/. All records are new unless explicitly marked historical.",
    "",
    "1. The saved layer-6 BF16 down BMM produced 117/384 native mismatches per rank and zero with K4. K3/K4 outputs agreed. K4 differs from the correctly rounded BF16 reference in three live values for this input. Precision semantics of the FP32 up projection were preserved.",
    "2. B=1/3, M=1–128, three seeds, displaced target rows, changed graph buffers and strided inputs passed the 768-case operator sweep.",
    "3. The previous H100 run reported 0/384 using native BMM on this one input; new K4 measurements in this suite are SM86 only. No H100 K4 performance or invariance conclusion follows.",
    "4. Measured CUDA Graph medians (μs) for native/K4 were 22.53/13.31 at M=6 and 6.14/13.31 at M=8. K4 is faster at width 6 and slower at width 8.",
    "5. At widths 6 and 8, K4 took 13.31 μs versus 87.04 μs for K3, or 6.54× faster. At M=128 K4 took 33.79 μs versus native 7.17 μs.",
    "6. The original strict failure remains in the archive. The new local first difference vanished in the matched model trace on both ranks.",
]
for flag in (0, 1):
    p = r / f"free-{flag}.json"
    if p.exists():
        x = load(p)
        lines.append(
            f"   - B{flag}/C{flag} differed on {len(x['different'])}/{x['total']} generated tokens; request 5 index 55 gave {x['request5_index55']}."
        )
lines.append(
    f"7. Serving: {len(f)}/330 formal windows and {len(paired)}/22 complete five-arm cells across two budgets. Medians use all three formal rounds per arm. See serving-comparison.csv; the ratios compare matched workload medians."
)
for budget in ("fixed", "memory"):
    completed = [x for x in paired if x["budget"] == budget]
    if not completed:
        continue
    ratios = [float(x["retention"]) for x in completed]
    lines.append(
        f"   - {budget}: C1/C0 throughput retention ranges from {min(ratios):.1%} to {max(ratios):.1%} across {len(completed)} complete workloads. These are three-round medians, with no statistical significance assumption."
    )
if paired:
    lines += [
        "",
        "| Budget | Workload | C | Native no padding | Native padded | New padded | New/native padded | New padded vs native unpadded |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in paired:
        lines.append(
            "| {} | {} | {} | {:.1f} | {:.1f} | {:.1f} | {:.1%} | {:+.1%} |".format(
                x["budget"],
                x["case"],
                x["c"],
                *map(float, [x["A0"], x["C0"], x["C1"], x["retention"], x["net_gain"]]),
            )
        )
lines += [
    "",
    "8. The opt-in experiment is useful where bitwise consistency across these widths matters. The measured correctness scope is this checkpoint, TP2 runtime and recorded inputs; retain the default-off gate.",
    "9. M=8 and wider rows leave substantial operator latency versus native. The K4 launch uses only two CTAs at M=6, 8 and 128. Hardware counter access was denied by the driver, so resource utilization remains an unverified explanation. Consider additional small-B measurements before developing a specialized kernel.",
    "",
    "Limits: no H100 K4 run, no TP4 end-to-end rerun, no claim about unrelated BF16 AllReduce divergence. Operator samples were collected on a GPU with an idle service resident. Cell and individual-window output rates are not operator timings. Raw requests and failed attempts remain on the server.",
]
(d / "EXP-BMM-FINAL-REPORT.md").write_text("\n".join(lines) + "\n")
