# Submitted code and checks

[English briefing](../MERGE-REVIEW.md) · [中文汇报](../MERGE-REVIEW.zh-CN.md) · [Performance index](../README.md)

GitHub review snapshot for the four heads below, checked on 20 December 2026 UTC. All four target the upstream [`vllm-rlt-plugin2` base at `7a4070d`](https://github.com/InferMatrixLab/vllm-rlt/commit/7a4070d43eb2a33b59989cc3f2e19ed1438bb411). None had merged at this snapshot. The comparison links isolate the changes to review even when GitHub includes the parent PR in the file list.

| PR | Submitted head | Review diff | Docs | CPU |
|---|---|---|---|---|
| [#257](https://github.com/InferMatrixLab/vllm-rlt/pull/257) · Open | [`15e8560`](https://github.com/NEMOyota/vllm-rlt/commit/15e856083a5952c9cbca0e66646557e9f2a2dfec) | [Plugin2 → head](https://github.com/NEMOyota/vllm-rlt/compare/7a4070d43eb2a33b59989cc3f2e19ed1438bb411...15e856083a5952c9cbca0e66646557e9f2a2dfec) | [success](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50521614301) | [failure](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50521614304/job/155888032295) |
| [#292](https://github.com/InferMatrixLab/vllm-rlt/pull/292) · Open | [`bf81f8d`](https://github.com/NEMOyota/vllm-rlt/commit/bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d) | [#257 → head](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...bf81f8dd140d6e90e6f432a2cf76ebd9d381be0d) | [success](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50538218681) | [failure](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50538218696/job/155939848387) |
| [#293](https://github.com/InferMatrixLab/vllm-rlt/pull/293) · Open | [`a3aff04`](https://github.com/NEMOyota/vllm-rlt/commit/a3aff04c0f014d27bcb3509d56668ef00cba6bfe) | [#257 → head](https://github.com/NEMOyota/vllm-rlt/compare/15e856083a5952c9cbca0e66646557e9f2a2dfec...a3aff04c0f014d27bcb3509d56668ef00cba6bfe) | [success](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50538535938) | [failure](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50538535980/job/155940841725) |
| [#294](https://github.com/InferMatrixLab/vllm-rlt/pull/294) · Draft | [`e309a49`](https://github.com/NEMOyota/vllm-rlt/commit/e309a490f697d219b2816109aed00c31d75864a1) | [Plugin2 → head](https://github.com/NEMOyota/vllm-rlt/compare/7a4070d43eb2a33b59989cc3f2e19ed1438bb411...e309a490f697d219b2816109aed00c31d75864a1) | [success](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50671065445) | [failure](https://github.com/InferMatrixLab/vllm-rlt/actions/runs/50671065428/job/156354981196) |

**Review order.** Start with [#257 and its ten inline threads](257-REVIEW.md). Both #292 and #293 branch from that commit, so reviewers can examine those two in either order. If #257 lands under a different SHA, compare the resulting trees and refresh each dependent diff before merging. Draft #294 starts at upstream Plugin2 and can be considered independently.

**CI still needs a green rerun.** Each linked CPU job stopped at a missing `torchvision` import. The [#257 author’s note](https://github.com/InferMatrixLab/vllm-rlt/pull/257#issuecomment-7873128057) reports reproduction on the unmodified base. In a separate environment where collection could proceed, an existing Looped Qwen test called `torch.cuda.is_current_stream_capturing()` without a usable CUDA device. See the [CPU control](../METHODS.md#cpu-regression) and [#294 regression table](../PR4-LOCAL.md#cpu-regression-and-scheduling-controls). Keep those two failure stages separate. The local control does not replace upstream CI.

## Which numbers belong to this code?

| Evidence | What actually ran | Appropriate use |
|---|---|---|
| [Matched follow-up](../profiles/README.md) | The first three submitted heads above and Plugin2 `7a4070d`, in six configurations | Measure the effect of #257, then compare #292 and #293 to #257 separately. Distinguish automatic paths from opt-ins. |
| [W1–W7](W1-W7.md) | Native vLLM, `61466c5` (F) and `48cb5a0` (G2) | Compare configured deployments on the same requests. F combines the submitted #257, #292 and #293. G2 adds the submitted #294 policy. |
| [Queue study](../QUALIFICATION.md#fairness-when-a-long-queue-forms) | F with original scheduling, plus three modes of `48cb5a0` | Evaluate the default and alternatives under the same resource budgets. |
| [Single-request follow-up](../PR4-PROFILING.md) | F and G2, with nobody else in the queue | Isolate the first decode transition. No running requests compete for priority here. |
| [Studies 01 and 02](../METHODS.md#builds) | Earlier revisions for several arms | Retain the original comparisons. Their D and E services predate the final executor selection and routing configuration. |
| [TP4](../README.md#four-gpu-check) | #257 `15e8560` | Check sparse padding against sparse, dense and native controls on four GPUs. No joint TP4 result is implied. |

[Exact source trees and Git bundle](../tools/pr4/README.md#1-recover-the-source-trees-without-updating-any-branch) · [Measured launches of the individual PRs](../profiles/repro/launches.json) · [Review of #294 without the other changes](../PR4-LOCAL.md)

Historical artifacts still use PR1, PR2, PR3 and PR4 for the work now in #257, #292, #293 and #294. Frozen artifacts retain their original labels. A link pinned to an older commit will always display that earlier document.
