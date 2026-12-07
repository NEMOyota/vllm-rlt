import json
from pathlib import Path
from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
class AuditScheduler(LoopAsyncScheduler):
    def _preempt_request(self,state):
        r=state.request
        with (Path(__import__('os').environ['QUAL_DATA'])/'preempt.jsonl').open('a') as f:
            print(json.dumps([r.request_id,r.num_output_tokens,r.num_computed_tokens]),file=f)
        return super()._preempt_request(state)

class ForceAuditScheduler(AuditScheduler):
    """Admit selected test victims through the scheduler's normal replay-safe preemption operation."""
    def schedule(self,throttle_prefills=False):
        from vllm.v1.request import RequestStatus
        if not hasattr(self,'_phaseb_forced'):self._phaseb_forced=set()
        victims=[state for state in self._request_states.values()
                 if 'preempttest' in state.request.request_id
                 and state.request.request_id not in self._phaseb_forced
                 and state.request.status==RequestStatus.RUNNING
                 and state.request.num_output_tokens>=5 and self._can_replay(state.request)]
        if any(state.num_in_flight_spans for state in victims):
            # Return a normal empty scheduler output and let already-submitted operations finish.
            from vllm.v1.core.sched.interface import PauseState
            previous=self.pause_state
            self.set_pause_state(PauseState.PAUSED_ALL)
            try:return super().schedule(throttle_prefills)
            finally:self.set_pause_state(previous)
        for state in victims:
            self._phaseb_forced.add(state.request.request_id)
            self._preempt_request(state)
        return super().schedule(throttle_prefills)

class _CancelGate:
    def schedule(self,throttle_prefills=False):
        from vllm.v1.core.sched.interface import PauseState
        active=(Path(__import__('os').environ['QUAL_DATA'])/'cancel-gate')
        if active.exists():
            tag=active.read_text().strip()
            known={s.request.request_id:s for s in self._request_states.values() if tag in s.request.request_id}
            survivors=[s for k,s in known.items() if any(f's{j}-' in k for j in (0,1,2))]
            if len(survivors)==3 and all(s.request.num_output_tokens>=5 for s in survivors):
                root=Path(__import__('os').environ['QUAL_DATA'])
                if not any(s.num_in_flight_spans for s in survivors):
                    (root/'cancel-ready').write_text(json.dumps([s.request.num_output_tokens for s in survivors]))
                    if not any('s3-' in k for k in known) and any('s4-' in k for k in known):
                        (root/'cancel-queued').touch()
                old=self.pause_state;self.set_pause_state(PauseState.PAUSED_ALL)
                try:return super().schedule(throttle_prefills)
                finally:self.set_pause_state(old)
        return super().schedule(throttle_prefills)
from vllm_rlt.core.scheduler import LoopScheduler
class GateSyncScheduler(_CancelGate,LoopScheduler):pass
