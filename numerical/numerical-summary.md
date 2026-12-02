# Full generated-output comparisons

Each chip ran 30 fixtures at ten seeds, with four arms and 16 generated tokens per target. A pair passes only when every request agrees on complete IDs, exit depths and finish reason. Multiple targets per fixture produce 1,880 target-request executions per chip.

| Comparison | B3 matching case/seed pairs | B4 matching case/seed pairs |
| --- | ---: | ---: |
| AB | 300/300 | 300/300 |
| BC | 300/300 | 300/300 |
| BD | 292/300 | 291/300 |
| CD | 292/300 | 291/300 |
| Total | 1184/1200 | 1182/1200 |
| Fixtures equal in all four arms | 292/300 | 291/300 |

There are twelve exceptional inputs across B3 and B4; five are shared. Per-case inputs are identified by fixture and input digests in the seed worker JSONs. First differing positions are one-based. [All pairs](numerical.csv) · [Exceptional inputs](exceptional-cases.csv) · [Request-level differences](../diagnostics/exceptional-requests.csv)

The dialogue labels mean A cache off, B prompt-only and C prompt plus generated. First-turn histories and second-turn inputs agreed in all 11 cases per chip. Nine cases matched completely on each chip (29/33 arm pairs). The short exception is seed 770929007 at position 2 (98/4316); the long exception is seed 797543261 at position 33 (198/24). [22 dialogue jobs](dialogue-summary.csv) · [66 dialogue pairs](dialogue-pairs.csv)

Both 16-token FIA logical-input checks passed against FP32 at atol 0.016 and rtol 0.02, with zero bad elements for the four requests per chip. Real-input FP64 follow-ups are listed separately. The optional vendor HF reference was skipped on both devices. [Operator results](operator-reference.csv) · [B3 investigations](../diagnostics/investigation-summary.md)
