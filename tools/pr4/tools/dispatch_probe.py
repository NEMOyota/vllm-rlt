"""Diagnostic-only scheduler mixin, never loaded in throughput windows."""
from vllm.v1.request import RequestStatus as RS


class DispatchProbe:
    def add_request(self, request):
        result = super().add_request(request)
        self.trace_event("add", req=request.request_id, prompt=request.num_prompt_tokens,
                         budget=request.max_tokens, arrival=request.arrival_time)
        return result

    def _select_and_reserve_batch(self, ready, capacity, throttle_prefills):
        kv = self._kv_cache_manager
        free = kv.block_pool.get_num_free_blocks()
        available = free - kv.watermark_blocks
        byid = {w.request_id:w for w in ready if w.progress is None}
        states = list(self._request_states.values())
        running = sum(s.request.status == RS.RUNNING for s in states)
        drain = sum(s.request.is_finished() and bool(s.num_in_flight_spans) for s in states)
        slots = min(self.max_num_active_seqs-running, self.max_num_seqs-running-drain)
        before = {}
        for st in states:
            r = st.request
            if r.status not in (RS.WAITING, RS.PREEMPTED):
                continue
            w = byid.get(r.request_id)
            need = None
            if w:
                end = r.num_computed_tokens+w.token_count
                need = kv.coordinator.get_num_blocks_to_allocate(
                    request_id=r.request_id, num_tokens=min(end,self.max_model_len),
                    new_computed_blocks=kv.empty_kv_cache_blocks.blocks, num_encoder_tokens=0,
                    total_computed_tokens=r.num_computed_tokens, num_local_computed_tokens=r.num_computed_tokens,
                    num_tokens_main_model=end, apply_admission_cap=False,
                    prefill_end=max(r.num_prompt_tokens,r.num_tokens-1))
            reason = ("slots" if slots<=0 else "throttle" if throttle_prefills and running
                      else "prefill_window" if capacity<=0 else "not_ready" if w is None
                      else "kv_at_entry" if need>available else "eligible_snapshot")
            before[r.request_id] = [r.status.name,reason,need]
        rf = getattr(self, "_running_first", self._core_fcfs)
        order = sorted(ready,key=lambda w:w.request_sort_key())
        changed = rf and order != sorted(order,key=lambda w:w.state.request.status!=RS.RUNNING)
        contenders = [w.request_id for w in order if w.request_id in before]
        incumbents = [w.request_id for w in order if w.request_id not in before and w.progress is None]
        result = super()._select_and_reserve_batch(ready, capacity, throttle_prefills)
        chosen, op, admitted = result
        chosen_ids = [span.request_id for _,span in chosen]
        event = dict(num=self._num_dispatches, op=op.value if op is not None else "empty",
                     tokens=sum(span.token_count for _,span in chosen), rows=len(chosen),
                     chosen=chosen_ids, free=free, slots=slots, window=capacity, waiting=before,
                     admitted=sorted(admitted), rf=rf, reordered=bool(changed),
                     rf_contested=bool(rf and contenders and set(incumbents).intersection(chosen_ids)),
                     d_enabled=getattr(self,"_first_decode_lookahead",False),
                     configured=getattr(self.options,'inkling_scheduling',None),
                     d_hits=[span.request_id for st,span in chosen if not span.prefill
                             and span.token_start==st.request.num_prompt_tokens
                             and op is self.layout.first_op and st.request.num_output_tokens==0
                             and st.request.num_output_placeholders>0],
                     bad_core=[span.request_id for st,span in chosen if not span.prefill
                               and span.token_start==st.request.num_prompt_tokens
                               and op.value=="core" and st.request.num_output_tokens==0])
        self.trace_event("dispatch", **event)
        return result
