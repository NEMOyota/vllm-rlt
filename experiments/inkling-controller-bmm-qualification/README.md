# Inkling controller BI BMM qualification

[Feature commit](https://github.com/NEMOyota/vllm-rlt/commit/ceeaf2db7b6a98677667b28b3108ea2002b6c610) · [Earlier RTX 3080 integration](https://github.com/NEMOyota/vllm-rlt/tree/d4b1e941fed566289986c92bdc8d606e48e76488/experiments/inkling-controller-bmm-integration)

The opt-in operator makes the controller down projection reproducible across tested batch widths. The startup provider covers the BMM compile keys observed during the measured serving interval. Full-model determinism and throughput equivalence remain open.

| Evidence | Report | Measurements |
|---|---|---|
| H100 TP4 operator replay | [Correctness](h100/CORRECTNESS.md) | [Four rank outputs and launch audit](h100/operators/) |
| H100 cold starts | [Compile keys](h100/COMPILE-KEY-AUDIT.md) | [Per-event compiler data](h100/bmm-compile-events.csv) |
| H100 serving and joint checks with #257 and #268 | [Qualification](h100/QUALIFICATION.md) | [192 windows](h100/serving-windows.csv) · [40 pairs](h100/pairs.csv) · [All comparisons](h100/comparison.csv) |
| Targeted H100 follow-up | [Separate retest](c128/FINAL-REPORT.md) | [Paired results](c128/paired.csv) · [60 target windows](c128/c128-windows.csv) |
| RTX 3080 TP2 dedicated warmup | [Cold and conditioned runs](rtx3080/PERFORMANCE.md) | [Compiler records](rtx3080/compiler.csv) · [Measured windows](rtx3080/windows.csv) |
| RTX 3080 joint checks | [Tree sequence](rtx3080/patch-trees.txt) | [TP2](rtx3080/qualification-2.json) · [TP4](rtx3080/qualification-4.json) |

Run `python3 verify.py` in this directory with the standard library to check the operator matrix, compiler cutoffs, window and request counts, paired throughput changes, and RTX 3080 results. Run `sha256sum -c SHA256SUMS` to verify the published files. This is a compact evidence export. It omits model weights, full engine logs, request payloads and tensor dumps. The offline checks use existing runs and do not launch a model.
