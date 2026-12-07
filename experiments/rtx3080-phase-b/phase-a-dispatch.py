from __future__ import annotations
def _pad_graph_inputs(self, runner: LoopModelRunner, step: LoopExecution, batch_req_state: BatchReqState, batch_desc: BatchExecutionDescriptor, rows: tuple[InputRowKey, ...]) -> BatchExecutionDescriptor:
    real_tokens = batch_req_state.num_tokens
    uniform_decode = real_tokens == len(rows) and (not any((span.prefill for span in step.spans)))
    graphs = runner._loop_cudagraph_manager
    assert graphs is not None
    if runner.parallel_config.tensor_parallel_size != 1:
        if not graphs.tp_decode_padding or not uniform_decode or batch_req_state.has_prefill or step.explicit_positions or step.merged_core or any((span.check_exit or span.block_start is not None or span.propose_draft or span.draft_coda or (span.depth != step.spans[0].depth) or (step.op is LoopOp.CORE and span.last_core != (span.depth == 2)) or (step.op is LoopOp.CODA and span.depth != 2) for span in step.spans)):
            return batch_desc
    verify_requests = None
    if all((span.verifies_block and span.token_count == graphs.verify_query_len for span in step.spans)):
        verify_requests = graphs.get_padded_verify_num_reqs(len(rows))
        uniform_decode = verify_requests is not None
    mode = graphs.mode.decode_mode() if uniform_decode else graphs.mode.mixed_mode()
    if verify_requests is not None:
        tokens = verify_requests * graphs.verify_query_len
    elif mode is CUDAGraphMode.FULL and uniform_decode and (not batch_req_state.has_prefill):
        tokens = graphs.padded_decode_size(real_tokens)
    elif mode is CUDAGraphMode.PIECEWISE:
        tokens = graphs.padded_piecewise_size(real_tokens)
    else:
        tokens = None
    if runner.parallel_config.tensor_parallel_size != 1 and (tokens is None or tokens == real_tokens):
        return batch_desc
    step.is_uniform_decode = uniform_decode
    if tokens is not None and (tokens > real_tokens or verify_requests is not None):
        if tokens > real_tokens:
            step.num_tokens_after_padding = tokens
        step.cudagraph_mode_override = mode
        query_width = graphs.verify_query_len if verify_requests is not None else 1
        batch_desc = replace(batch_desc, cg_mode=mode, num_reqs=tokens // query_width if mode is CUDAGraphMode.FULL else None, num_tokens=tokens, uniform_token_count=query_width if mode is CUDAGraphMode.FULL else None, max_query_len=query_width if mode is CUDAGraphMode.FULL else None)
    return batch_desc
