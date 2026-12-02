# Two single-request prefix hits
On B3, disabling FIA restored full-output agreement for edge_p17 / 355234819 (position 4, 447 → 302) and total512_p128 / 114281796 (position 9, 302 → 447). Donor/borrowed KV comparisons, physical mapping, positions and mask checks passed. Both cases had a top-two tie in one arm.

| Case | Frozen call FIA vs SDPA maximum absolute difference | FP64 reference | Remaining question |
| --- | ---: | --- | --- |
| edge_p17 | 0 | Both within tolerance | The sampled call agreed exactly; the first call to differ remains unidentified. |
| total512_p128 | 0.00048828125 | Both within tolerance | The local difference and route toggle support a numerical-path contribution. The sampled layer alone does not prove token-level causality. |

Both whole-model results retain DIAGNOSTIC. [Toggle controls](reports/hit-controls.md) · [Scores, KV checks and replay](reports/hit-replays.md) · [Protocol](https://github.com/NEMOyota/vllm-rlt/blob/049c79f/docs/recipes/ascend-fia-hit.md)
