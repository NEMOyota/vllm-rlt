# Source audit

| Component | Revision / finding |
|---|---|
| Upstream Plugin2 base | 7085121b2b66214395700db04b18cc92d6b5f679 |
| PR 257 | Open, head 74cbb7363e616e41691ca4f61d158af3e96f6a28, base 704326a12f8a5ca5fc2cd3bdcbd04456931534d5 |
| Joint qualification | Merge tested 8388958292cc0fad05e630ef9bfb8dc3550108a2 into 7085121 on an experimental branch. Preserve positions_index and the upstream (result, replayed) return contract alongside required-replay fail-stop. Includes the previously qualified eligibility correction. |
| PR 266 | Open, head 976a93d49b2f4360b35b0245b0dc48309e8ef49e on 7085121. Touches graph execution tests, cuda_graph.py and input_batch.py. CPU graph/ordinary-input suite run on a separate combined checkout. |
| vLLM | pyproject pins 0.35.0rc0. Image reported g6b013f577. Pinned source 6b013f57739fd3d7d3d009921b5391b27825cc49 predates the optimized BMM. |
| Prior experiment | 0424f9cd68581dda5150e62e3e2a0f96d32f6910, experiments/bmm69655, imports and kernel extracted under Apache-2.0. |

MRv2 GPUModelRunner.load_model invokes the native loader before init_model_state. The loader completes process_weights_after_loading, including Inkling's stacked controller storage-alias checks. Speculator/LoRA wrapping can precede state initialization and is excluded by the opt-in configuration guard. The binder retains the native modules, registered buffers, parameters and state-dict names. Reloading values in those buffers preserves the references used by the bound method. Replacing a model object at runtime has not been qualified. The compatibility scope assumes homogeneous rank configuration and standard vLLM executor startup; any unsupported local rank rejects startup rather than switching backend. No new distributed agreement protocol is introduced.

Pinned native blend has an SM12x-specific GEMM branch. Only the SM86/SM90 branch is reproduced by the opt-in method; default startup retains the original blend on every device. Compact/packed execution in this revision requires the prefill pipeline, which is TP1-only. The observed instance-binding precedent is bind_uniform_decode_plan in RLT and configure_shared_experts_310 in vllm-ascend. These are implementation precedents, not a community review decision.

- [Native controller](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/models/inkling2/nvidia/loop.py#L113)
- [Native loading sequence](https://github.com/vllm-project/vllm/blob/6b013f57739fd3d7d3d009921b5391b27825cc49/vllm/v1/worker/gpu/model_runner.py#L407)
- [RLT metadata binder](https://github.com/InferMatrixLab/vllm-rlt/blob/7085121b2b66214395700db04b18cc92d6b5f679/vllm_rlt/models/inkling2/metadata.py#L79)
- [Ascend instance adaptation](https://github.com/vllm-project/vllm-ascend/blob/65278fbc5d0254edca06301638577800bd054eef/vllm_ascend/_310p/fused_moe/shared_experts.py#L88)
