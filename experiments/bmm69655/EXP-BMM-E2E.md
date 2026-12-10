# Full TP2 model correctness

All four arms used sync scheduling, 100 blocks, the original 8×(8,88) request plan and frozen checkpoint. B uses dense exact graphs, C sparse+padded graphs. The bounded fixed-input runs and unforced generation runs were independent service starts. Both TP ranks were checked.

| Down implementation | Stage 36 widths | Stage 38 layer 6 down mismatches | Gain/forget mismatches | Post-blend mismatches | Effective residual stack |
|---|---|---:|---:|---:|---|
| Native, rank 0 | 6 / 8 | 117 | 27648 | 3033 | different |
| Native, rank 1 | 6 / 8 | 117 | 27648 | 3033 | different |
| #69655, rank 0 | 6 / 8 | 0 | 0 | 0 | equal |
| #69655, rank 1 | 6 / 8 | 0 | 0 | 0 | equal |

The comparison uses member and token position and excludes unowned expert slots with the recorded router mask. Both replacement ranks matched at all comparable taps and effective stacks in stages 36–38.

Native: 31/704 generated tokens differ across B/C; affected members [5]. Member 5 index 55: [30970, 1775]. Of 96 uniquely mapped full-vocabulary logit vectors, 84 differ and 0 change argmax. 0 entries were missing or ambiguous.
#69655: 0/704 generated tokens differ across B/C; affected members []. Member 5 index 55: [1775, 1775]. Of 96 uniquely mapped full-vocabulary logit vectors, 0 differ and 0 change argmax. 0 entries were missing or ambiguous.

The historical EXP02 failure is retained. The trace only establishes the first changed operator through stage 38 and compares later sampled logits.

long-state-comparison.json groups keyed per-request snapshots into matching and differing physical geometry. It covers inputs, rank-local KV, four convolution streams, stack, bank and logits. Every uniquely paired snapshot was bitwise equal for B1/C1, including visits with different physical geometry. This statement applies to the sampled visits.
