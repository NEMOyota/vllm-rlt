"""Supplementary CPU checks. Does not edit the working tree or run a model."""
import json
from tests.plugin.test_core_continuation import make_continuation

structural = {
    "finished_req_ids": {"other"}, "preempted_req_ids": {"a"},
    "scheduled_new_reqs": [object()], "discarded_states": {"a": (9,)},
    "new_block_ids_to_zero": [18], "kv_cache_block_copies": [object()],
    "new_block_ids": [None, ([17],)],
}
soft = {
    "has_structured_output_requests": True,
    "scheduled_spec_decode_tokens": {"a": [21]},
    "scheduled_encoder_inputs": {"a": [0]},
    "new_token_ids": [[17], [18]],
}
for tp in (1, 2, 4):
    for width in (2, 4):
        for skipped in (True, False):
            for name, value in {"unchanged": None, **structural, **soft}.items():
                r, out, step = make_continuation(tp=tp, coordinated=tp>1, width=width)
                b = r._loop_input_builder
                batch = b.prepared_batch
                assert batch.replay_frame is not None
                unpack = batch.packed_state.unpack
                if name != "unchanged":
                    obj = out.scheduled_cached_reqs if name in ("new_token_ids","new_block_ids") else out
                    setattr(obj, name, value)
                if not skipped:
                    r._update_loop_requests(out)
                hit = b.try_bind_core_replay(r, step, out, single_group=True, forward_args=((), {}))
                assert hit == (name == "unchanged"), (name, tp, width, skipped)
                if not hit:
                    assert step.prepared_batch is None
                    assert b.prepared_batch is None or b.prepared_batch.replay_frame is None
                    assert not b.try_bind_core_replay(r, step, out, single_group=True, forward_args=((), {}))
                    assert unpack.call_count == int(name in structural and not skipped)
                    r._update_loop_requests(out)
                    assert unpack.call_count == int(name in structural)
                print(json.dumps(dict(tp=tp, width=width, bypass=skipped, field=name, hit=hit, unpacks=unpack.call_count)))
