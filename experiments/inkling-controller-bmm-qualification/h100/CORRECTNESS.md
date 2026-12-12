# H100 TP4 operator correctness

All four ranks passed 804 cases each, **3,216 in total**, on [ceeaf2d](https://github.com/NEMOyota/vllm-rlt/commit/ceeaf2db7b6a98677667b28b3108ea2002b6c610). Each rank used two loaded controller layouts (1 and 3 streams), seeds 257–259 and 134 widths (1–129, 255, 256, 257, 511 and 512).

[Rank 0](operators/operator-r0.json) · [Rank 1](operators/operator-r1.json) · [Rank 2](operators/operator-r2.json) · [Rank 3](operators/operator-r3.json) · [Rank results](operators/operators.json)

In `points` the first four entries are streams, seed, M and the live row index. The following five counts compare output bytes, in order.

1. Eager BI BMM against the pinned invariant operator.
2. The selected row against the unchanged reference.
3. Eager output against graph replay.
4. Graph replay on changed inputs against the pinned operator.
5. The preserved row moved to the last position against the original reference.

The final entry counts non-finite replay outputs. All six counters were zero. The harness also checked 64-element canaries on each side of the eager output and verified unchanged weight hashes. Separate blend and launch checks are excluded from the 3,216 count.

On the archived RTX 3080 stage-38 operands, the default H100 kernel also matched between 6 and 8 rows. BI BMM matched the pinned invariant kernel. Three elements differed from the FP64 product rounded to BF16 in each source replay. The claim concerns stability across widths under the same implementation.

See [joint qualification](QUALIFICATION.md) for model-level limits and the quality smoke test.
