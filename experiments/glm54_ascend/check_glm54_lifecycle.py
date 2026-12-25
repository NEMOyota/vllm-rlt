"""Synchronous, isolated engine test for abort, forced preemption and recomputation."""

from __future__ import annotations

from .m1_job import RANKS, fixed_prompt
from .native_smoke import CheckFailed, token_hash


def check_workers(llm, active: int) -> None:
    pending = llm.collective_rpc("glm54_pending", timeout=120)
    if sorted(x["rank"] for x in pending) != RANKS or any(
        x["anchors"] != [7] * active or x["packed"] or x["live"] != active for x in pending
    ):
        raise CheckFailed(f"unexpected_worker_state_expected_{active}")


def check_lifecycle(llm, info: dict) -> None:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    if engine.vllm_config.scheduler_config.async_scheduling:
        raise CheckFailed("lifecycle_needs_synchronous_steps")
    usage = scheduler.get_kv_cache_usage()
    params = SamplingParams(
        temperature=0,
        seed=0,
        max_tokens=2,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    def submit(name: str, n=129):
        prompt = {"prompt_token_ids": fixed_prompt(llm.get_tokenizer(), n)}
        return engine.add_request(name, prompt, params)

    def advance(active: int):
        # At a drained sync boundary both requests have saved Core[0] and
        # neither has sampled. Require this evidence before injecting faults.
        for _ in range(2):
            if engine.step():
                raise CheckFailed("early_output")
        check_workers(llm, active)

    def finish(expected_id: str):
        results = []
        for _ in range(32):
            if not scheduler.has_requests() and not engine.has_unfinished_requests():
                break
            results.extend(engine.step())
        else:
            raise CheckFailed("lifecycle_did_not_drain")
        if (
            len(results) != 1
            or not results[0].finished
            or results[0].request_id != expected_id
            or len(results[0].outputs) != 1
            or len(results[0].outputs[0].token_ids) != 2
        ):
            raise CheckFailed("unexpected_output_after_recovery")
        check_workers(llm, 0)
        if scheduler.get_kv_cache_usage() != usage:
            raise CheckFailed("kv_not_released")
        return list(results[0].outputs[0].token_ids)

    submit("control")
    control = finish("control")
    submit("survivor")
    cancelled = submit("victim", 128)
    advance(2)
    engine.abort_request(["victim"])
    if scheduler.has_request(cancelled) or finish("survivor") != control:
        raise CheckFailed("cancel_recovery")
    info["cancel_after_core0"] = "PASS"
    key = submit("victim")  # Reuse the public ID with different input and fresh KV.
    advance(1)
    request = scheduler._request_states[key].request
    before = request.num_preemptions
    if not engine.reset_prefix_cache(reset_running_requests=True):
        raise CheckFailed("preemption_not_performed")
    if request.num_preemptions != before + 1 or request.num_computed_tokens != 0:
        raise CheckFailed("missing_preemption_evidence")
    advance(1)
    if finish("victim") != control:
        raise CheckFailed("replayed_output_mismatch")
    info.update(preemptions=1, replayed=True, worker_leaks=0, control_sha256=token_hash(control))
