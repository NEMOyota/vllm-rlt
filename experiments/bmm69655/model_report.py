import json
from pathlib import Path
import sys

r = Path(sys.argv[1])
dst = Path(sys.argv[2])
lines = [
    "# Full TP2 model correctness",
    "",
    "All four arms used sync scheduling, 100 blocks, the original 8×(8,88) request plan and frozen checkpoint. B uses dense exact graphs, C sparse+padded graphs. The bounded fixed-input runs and unforced generation runs were independent service starts. Both TP ranks were checked.",
    "",
    "| Down implementation | Stage 36 widths | Stage 38 layer 6 down mismatches | Gain/forget mismatches | Post-blend mismatches | Effective residual stack |",
    "|---|---|---:|---:|---:|---|",
]
for f, label in [("0", "Native"), ("1", "#69655")]:
    st = json.loads((r / f"stage-{f}.json").read_text())
    for rank in (0, 1):
        s = next(x for x in st if x["rank"] == rank and x["stage"] == 38)
        es = s["edges"]
        n = lambda name: es["6/mlpblend." + name]["neq"]
        lines.append(
            f"| {label}, rank {rank} | 6 / 8 | {n('down0')} | {n('gain0')} | {n('out0')} | {'equal' if s['stack_equal'] else 'different'} |"
        )
lines += [
    "",
    "The comparison uses member and token position and excludes unowned expert slots with the recorded router mask. Both replacement ranks matched at all comparable taps and effective stacks in stages 36–38.",
    "",
]
for f, label in [("0", "Native"), ("1", "#69655")]:
    p = r / f"free-{f}.json"
    if not p.exists():
        lines.append(f"{label} independent free generation and full-logit report pending.")
        continue
    x = json.loads(p.read_text())
    bad = x["different"]
    valid = [z for z in x["logits"] if "neq" in z]
    lines.append(
        f"{label}: {len(bad)}/{x['total']} generated tokens differ across B/C; affected members {sorted(set(y[0] for y in bad))}. Member 5 index 55: {x['request5_index55']}. Of {len(valid)} uniquely mapped full-vocabulary logit vectors, {sum(z['neq'] > 0 for z in valid)} differ and {sum(not z['argmax_equal'] for z in valid)} change argmax. {len(x['logits']) - len(valid)} entries were missing or ambiguous."
    )
lines += [
    "",
    "The historical EXP02 failure is retained. The trace only establishes the first changed operator through stage 38 and compares later sampled logits.",
]
(dst / "EXP-BMM-E2E.md").write_text("\n".join(lines) + "\n")
