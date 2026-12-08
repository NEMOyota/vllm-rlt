# Round 5 B2 offline semantic validation

The single-H100 native chunk checkpoint produced two reproducible results. The historical strict comparison passes **0/3** and the semantic comparison passes **3/3**. Both use the same 35 captured steps and three 35-step replays. Neither verdict measures PD.

| Check | chunkrep1 | chunkrep2 | chunkrep3 |
|---|---|---|---|
| Original strict input signature | FAIL at step 34 | FAIL at step 34 | FAIL at step 34 |
| Semantic input signature | PASS | PASS | PASS |
| Physical request slots | 35/35 | 35/35 | 35/35 |
| Raw words at indices 2 and 6 (capture was 3774, 3582) | 1806, 1598 | 4094, 4814 | 3550, 3038 |

## Evidence and comparison rule

The experiment baseline is `2221a71`. Its direct child `0f33d61704de1dffc01e11393832b664ae15404e` supplied the slot restoration and consumer probe used on the H100. The original file is `round5-0f33d61-b2.2EgSOp.tgz`. Its SHA-256 is:

~~~text
9bd86dc1c38639fc2fae708ce762669f84dd08e1b7ed5c3fc7a7a54b5a88527e
~~~

The new inspector verifies the archive digest before extracting into a temporary directory. It first runs the original strict analyzer. Its entire result matches the archived `native-input-check.json`, including `UNMATCHED_GEOMETRY`. A second invocation constructs independent comparison signatures. The original runner, exit code and evidence remain available for audit.

At step 34 request 6 occupies physical slot 3. It decodes one token with sequence length 159. In attention plan 0, the nine int32 words comprise two batch vectors with four-word alignment and a semaphore at index 8. Each vector has one live entry. The only varying words correspond to lane 2 in each vector. All 48 layer/pass visits dispatch to `rel_decode_attention` and the recorded layer scopes contain no read of this metadata. The decode call passes its block table, lengths and split count explicitly. [Allocator](https://github.com/vllm-project/flash-attention/blob/1b32c5caf71f5183248bdeda0855d4669b1d8744/hopper/flash_api.cpp#L692-L713) · [Preparation kernel](https://github.com/vllm-project/flash-attention/blob/1b32c5caf71f5183248bdeda0855d4669b1d8744/hopper/flash_prepare_scheduler.cu#L195-L207) · [Pinned vLLM decode call](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/models/inkling2/nvidia/attention.py#L575-L599)

Only indices 2 and 6 in **that step and plan** are normalized in memory. All seven other words, including both live entries and the semaphore, retain exact comparison. Other plans, steps, request slots, visits, scheduler allocations and tensor layouts retain the original checks. Block IDs are local to each wave. Across waves, the original analyzer checks a consistent page relocation and validates physical writes against the block table and token positions. When inspecting a second extracted copy, the semantic inspector also verifies each wave's physical arrays against its own authenticated original, including unused table tails.

This profile covers the archived session and copies of it. The archive does not identify the loaded FlashAttention binary by build hash. The inspector therefore binds the exception to this collector, archived runtime identity, startup log, launch configuration and recorded schema. An unknown archive, build, metadata layout, missing evidence or unrecognized consumer produces `BLOCKED`. A new run needs independently verified build and layout evidence before using the same exception.

## Reproduction on CPU

Set `ROUND5_B2_ARCHIVE` to the original archive path. Run from the repository root with Python 3.12 and the Round 5 CPU test dependencies:

~~~bash
H=examples/inkling_pd/h100
sha256sum "$ROUND5_B2_ARCHIVE"
python "$H/round5_b2_semantic.py" "$ROUND5_B2_ARCHIVE" > b2-offline-result.json
export ROUND5_B2_ARCHIVE
CUDA_VISIBLE_DEVICES="" python -m pytest "$H/test_round5_b2_semantic.py" -q
~~~

The inspector writes JSON to stdout. The command above saves a new file in the caller's directory. JSON contains both comparisons and the archive SHA-256. Exit codes are 0 for semantic match, 1 for mismatch and 2 for blocked evidence. To inspect an independent extracted copy, append `--attempt /path/to/round5-native-d0x3nklf` and preserve its parent `commit.txt`. The original `round5_native.py inspect FOLDER` continues to report the strict result and exit 1 on this capture.

## CPU controls

| Change applied to an isolated copy | Observed result |
|---|---|
| Change only words 2 and 6 in step 34, plan 0 | Strict 0/3, semantic 3/3 |
| Flip each of indices 0, 1, 3, 4, 5, 7 and 8 in turn | Semantic mismatch at step 34 for the modified replay |
| Change word 2 in another plan or at another step | Semantic mismatch |
| Move request 6 to a different physical slot | Semantic mismatch on slots |
| Change a live block, an unused block-table entry or a physical write index | Semantic mismatch on the modified array |
| Change metadata shape, omit dtype, change consumer, runtime or collector, or provide an unknown archive | BLOCKED |

The archive includes full logits at positions 127, 143 and 132 for requests 0, 1 and 4 respectively. All nine capture/replay vector comparisons are byte-identical. There is no full-logit sample for request 6 at step 34. No GPU service or Gate 5 was started for this review.

The combined CPU run covered the repository `tests/` suite and `examples/inkling_pd/h100/` with the H100 archive supplied. It reported **630 passed, 200 skipped and 26 subtests passed**. The changed Python files passed Ruff lint and format checks. The initial environment exposed the upstream vLLM checkout's top-level `examples` package ahead of this repository's namespace, causing two import errors. The verified run exposed only the pinned upstream `vllm` package on `PYTHONPATH` and used this checkout for its examples.
