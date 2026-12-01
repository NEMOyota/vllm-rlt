"""Real-input numerical and persistent-engine stability scenarios."""

import gc
import math
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from benchmarks.ascend_phase2.fixtures import FULL, OUTPUTS, workload
from benchmarks.ascend_phase2.workload import (
    BUDGET,
    SEED,
    WORKLOADS,
    cache_tree,
    check_drained,
    cohort,
    digest,
    engine,
    pool,
    sample,
    workload_inputs,
)
from benchmarks.ascend_single_fia_report import first_diff


def numerical(model, seed, arm):
    return {name: numerical_case(model, seed, arm, case) for name, case in FULL.items()}


def numerical_case(model, seed, arm, case, *, paged_prefill=True, observe=None, observe_donor=None):
    donor, miss, targets, fillers = workload(case, model.config.vocab_size, seed=seed)
    capacity = case.prefix + case.suffix + OUTPUTS - 1
    blocks = 4 * math.ceil(capacity / 16) * (case.count if case.tight_pool else case.count + 1)
    e = engine(
        model,
        arm,
        blocks,
        case.count,
        case.count * capacity,
        chunk=capacity,
        paged_prefill=paged_prefill,
    )
    try:
        with observe_donor(e) if observe_donor else nullcontext():
            primer = cohort(e, [miss if arm == "C" else donor], 1, "donor")
        for i in range(0, len(fillers), case.count):
            cohort(e, fillers[i : i + case.count], 1, f"churn-{i}")
        with observe(e) if observe else nullcontext() as observation:
            row = cohort(e, list(targets.values()), OUTPUTS, "target")
        expected = list(case.starts("reuse" if arm == "D" else "off").values())
        result = dict(
            input_sha=row["input_sha"],
            outputs=row["outputs"],
            hits=row["hits"],
            expected_hits=expected,
            rows=row["rows"],
            fia=row["fia"],
            fixture_sha=digest([donor, miss, targets, fillers]),
        )
        if observation is not None:
            result.update(
                observation,
                primer_input_sha=primer["input_sha"],
                primer_hits=primer["hits"],
                sdpa=row["sdpa"],
                chunks=row["chunks"],
                spans=row["spans"],
                drain=row["drain"],
            )
        return result
    finally:
        e.close()


def dialogue(model, seed, long=False):
    from benchmarks import ascend_generated_kv as turn

    case = turn.CASES["long" if long else "short"]
    diagnostics = long or seed == SEED
    rows, errors, comparisons, refs = {}, [], {}, {}
    for arm in "ABC":
        diag = {} if diagnostics else None
        e = turn.build_engine(model, arm)
        try:
            row = turn.exercise(e, arm, case, seed, diag)
        finally:
            e.close()
        rows[arm] = row
        errors.extend(row["issues"])
        if diag is not None:
            logits = diag["logits"].float().flatten()
            v, ix = logits.topk(2)
            row["first_logits"] = dict(
                finite=bool(logits.isfinite().all()),
                top_ids=ix.tolist(),
                scores=v.tolist(),
                margin=float(v[0] - v[1]),
            )
            if not row["first_logits"]["finite"]:
                errors.append("nonfinite first logits")
            for other, ref in refs.items():
                ev = turn.numeric_report(
                    ref, diag, same=turn.compare(rows[other], row)["same_second_input"]
                )
                comparisons[other + arm] = ev
                if ev.get("finite") is False:
                    errors.append("nonfinite KV or logits")
            refs[arm] = diag
    same, pairs = turn.compare_round(rows)
    return dict(
        status="FAIL"
        if errors
        else "DIAGNOSTIC"
        if not same or any(p["status"] != "PASS" for p in pairs)
        else "PASS",
        rows=rows,
        errors=errors,
        pairs=pairs,
        numeric=comparisons,
    )


def boundaries(model):
    results = {}
    for length in (1, 15, 16, 17, 31, 32, 33, 255, 256, 257):
        ids = [3 + i % (model.config.vocab_size - 3) for i in range(length)]
        e = engine(model, "D", 192, 1, 256)
        try:
            cold = cohort(e, [ids], 1, "donor")
            same = cohort(e, [ids], 1, "same")
            longer = cohort(e, [ids + [2]], 1, "longer")
            expected = [0, (length - 1) // 16 * 16, length // 16 * 16]
            hits = [r["hits"][0] for r in (cold, same, longer)]
            results[length] = dict(hits=hits, expected=expected, passed=hits == expected)
        finally:
            e.close()
    return dict(
        status="PASS" if all(v["passed"] for v in results.values()) else "FAIL", cases=results
    )


def operator_probe():
    from benchmarks import ascend_paged_prefill_probe as probe

    row = {"environment": {}}
    probe.trial(SimpleNamespace(case="c4_h1", seed=SEED, page=16, layout="rlt", profile=False), row)
    return row


def active_republish(e, tokens, cold):
    """Use real donor KV, then isolate the live-owner/eviction ordering at the manager boundary."""
    from benchmarks.ascend_full_tail import snapshot
    from benchmarks.ascend_generated_kv import capture_kv
    from benchmarks.p109_publication import observe_publication

    check_drained(e, clear=True)
    c = e.cache_manager
    cohort(e, [tokens], 1, "owner-primer")
    groups = snapshot(c, tokens)
    if len(groups) != 2 or not c.allocate("pinned-owner", 32, prefix=groups):
        raise AssertionError("unable to pin two complete donor pages")
    tables = c.plane_block_tables("pinned-owner")
    before = capture_kv(c, tables, 0, 32)
    c.publish_prefix("pinned-owner", tokens, 32)
    # Create a colder, independently evictable chain without borrowing this owner's pages.
    # The cached leaves of the older pinned owner must be visited before enough blocks reclaim.
    if not c.allocate("temporary", 96):
        raise AssertionError("temporary allocation")
    for depth, t in enumerate(c.plane_block_tables("temporary")):
        for layer in range(c.num_layers):
            for block in t:
                c.key_cache[block, layer].zero_()
                c.value_cache[block, layer].zero_()
    e.model_runner.synchronize()
    c.mark_imported_prefix("temporary", 96)
    c.publish_prefix("temporary", cold, 96)
    c.free("temporary")
    with observe_publication(c, "counts") as audit:
        if not c.allocate("pressure-claim", 128) or c.lookup_prefix(tokens + [1]):
            raise AssertionError("expected the live owner's index to be evicted")
        c.publish_prefix("pinned-owner", tokens, 32)
    after = capture_kv(c, tables, 0, 32)
    if (
        audit["epoch_invalidations"] != 1
        or snapshot(c, tokens) != groups
        or any(
            not torch.equal(x.view(torch.int16), y.view(torch.int16))
            for key in before
            for x, y in zip(before[key], after[key], strict=True)
        )
    ):
        raise AssertionError("republication or pinned KV identity failed")
    c.free("pressure-claim")
    c.free("pinned-owner")
    return dict(
        invalidations=audit["epoch_invalidations"],
        evictions=audit["evictions"],
        republished_pages=len(groups),
        hashes=audit["total_hashes"],
        drain=check_drained(e),
    )


def stability(model, name, cycles):
    from benchmarks.ascend_full_tail import snapshot
    from benchmarks.ascend_generated_kv import capture_kv
    from benchmarks.ascend_leaf_eviction import inventory

    w = WORKLOADS["W4"]
    vocab = model.config.vocab_size
    e = engine(
        model,
        "D",
        pool(w) if name == "S1" else 40 if name == "S3" else 48,
        32 if name == "S1" else 4,
        BUDGET["W4"] if name == "S1" else 256,
    )
    c = e.cache_manager
    rows = []
    histories = {}
    differences = []
    try:
        donor, targets, _ = workload_inputs(w, SEED, vocab)
        if name == "S1":
            primer = cohort(e, [donor[: w.prefix]], 1, "primer")
            histories["primer"] = donor[: w.prefix] + primer["outputs"][0]["ids"][:-1]

        def run(prompts, n, tag):
            r = cohort(e, prompts, n, tag, audit=True)
            for i, (p, o) in enumerate(zip(prompts, r["outputs"], strict=True)):
                histories[f"{tag}-{i}"] = p + o["ids"][:-1]
            return r

        for j in range(cycles):
            epoch = c._prefix_epoch
            if name == "S1":
                row = run(targets, w.outputs, f"wave{j}")
                if j:
                    for i, (x, y) in enumerate(
                        zip(rows[0]["target"]["outputs"], row["outputs"], strict=True)
                    ):
                        if diff := first_diff(x["ids"], y["ids"]):
                            differences.append(dict(cycle=j, request=i, **diff))
                data = dict(target=row)
            elif name == "S2":
                # Two unrelated sessions; a real generated page completes each 32+17 history.
                prompts = [[(100 + j * 8 + i) % vocab] + targets[i][1:32] for i in range(2)]
                first = run(prompts, 17, f"turn{j}")
                cont = [
                    p + o["ids"] + [3, 7] for p, o in zip(prompts, first["outputs"], strict=True)
                ]
                second = run(cont, 4, f"reply{j}")
                if second["hits"] != [48, 48]:
                    raise AssertionError("generated history did not supply three pages")
                branch = list(cont[0])
                branch[23] = (branch[23] + 1) % vocab
                rid = f"reuse{j}-0"
                e.add_request(rid, branch, sample(8))
                e.step()
                if c._allocations[rid].reused_prefix_tokens != 16:
                    raise AssertionError("incorrect branch hit before cancellation")
                e.abort_request(rid)
                e.model_runner.synchronize()
                check_drained(e)
                histories[rid + "-cancel"] = branch
                retry = run([branch], 4, f"reuse{j}")
                data = dict(first=first, second=second, retry=retry, cancelled=rid)
            else:
                hot = [1] + donor[1:32]
                cold = [2 + j % (vocab - 2)] + targets[0][1:96]
                first = run([hot], 65, f"hot{j}")
                history = hot + first["outputs"][0]["ids"]
                pages = snapshot(c, history)
                tables = list(zip(*pages))
                before = capture_kv(c, tables, 0, len(pages) * 16)
                pressure = run([cold], 1, f"cold{j}")
                surviving = snapshot(c, history)
                if not (0 < len(surviving) < len(pages)) or surviving != pages[: len(surviving)]:
                    raise AssertionError(
                        "expected a reachable surviving physical prefix under pressure"
                    )
                after = capture_kv(c, list(zip(*surviving)), 0, len(surviving) * 16)
                for key, pair in after.items():
                    for old, new in zip(before[key], pair, strict=True):
                        if not torch.equal(
                            old[: len(surviving)].view(torch.int16), new.view(torch.int16)
                        ):
                            raise AssertionError("surviving KV contents changed under pressure")
                revisit = run([history + [4] * 7], 16, f"revisit{j}")
                # Admission may evict more leaves when reserving its private suffix.
                if not 0 < revisit["hits"][0] <= 16 * len(surviving):
                    raise AssertionError("invalid pressure revisit")
                if pressure["audit"]["reclaimed_physical"] <= 0:
                    raise AssertionError("pressure did not reclaim physical blocks")
                data = dict(
                    first=first, pressure=pressure, revisit=revisit, verified_pages=len(surviving)
                )
            inv = inventory(c, histories)
            if inv["unreachable"] or cache_tree(c):
                raise AssertionError("indexed history is unreachable")
            rows.append(
                dict(
                    **data,
                    cycle=j,
                    drain=check_drained(e),
                    entries=inv["entries"],
                    evictions=c._prefix_epoch - epoch,
                    leaf_heap=len(c._prefix_leaves),
                )
            )
        if name == "S2" and cycles >= 2 and not any(row["evictions"] for row in rows):
            raise AssertionError("multi-session run did not exercise leaf eviction")
        return dict(
            status="DIAGNOSTIC" if differences else "PASS",
            rows=rows,
            differences=differences,
            active_owner_probe=active_republish(e, hot, cold) if name == "S3" else None,
            final=check_drained(e, clear=True),
        )
    finally:
        e.close()


def hf_reference(model, model_dir, hf_dir):
    from copy import deepcopy

    from transformers import AutoModelForCausalLM

    from benchmarks.ascend_prefix_resident_capacity import fingerprint

    if not hf_dir or not hf_dir.is_dir():
        return dict(status="SKIP", reason="pinned local official HF snapshot not supplied")
    sha = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
    from benchmarks.incremental_prefix_hash import git

    if hf_dir.name != sha and git(hf_dir, "rev-parse", "HEAD") != sha:
        raise ValueError("unverified HF snapshot revision")
    if fingerprint(hf_dir) != fingerprint(model_dir):
        raise ValueError("HF config/weights differ from the native checkpoint")
    ids = workload(FULL["p128_s8"], model.config.vocab_size, seed=SEED)[2]["target-0"]
    e = engine(model, "B", 96, 1, 256)
    try:
        native = cohort(e, [ids], 16, "hf-check")["outputs"][0]
    finally:
        e.close()
    gc.collect()
    hf = (
        AutoModelForCausalLM.from_pretrained(
            hf_dir,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("npu:0")
    )
    if hf.config.total_ut_steps != 4:
        raise ValueError("expected official four-loop Ouro")
    t = torch.tensor([ids], device="npu:0")
    # Full-history eager reference avoids a version-specific DynamicCache adapter.
    generation = deepcopy(hf.generation_config)
    generation.eos_token_id = None
    generation.forced_eos_token_id = None
    pred = hf.generate(
        t,
        attention_mask=torch.ones_like(t),
        do_sample=False,
        use_cache=False,
        generation_config=generation,
        max_new_tokens=16,
        exit_at_step=3,
        use_weighted_exit=False,
        logits_to_keep=1,
        return_dict_in_generate=True,
    )
    tokens = pred.sequences[0, len(ids) :].tolist()
    # Check raw logits before any generation processors.
    logits = hf(
        t,
        attention_mask=torch.ones_like(t),
        use_cache=False,
        exit_at_step=3,
        use_weighted_exit=False,
        logits_to_keep=1,
    ).logits
    finite = bool(torch.isfinite(logits).all())
    diff = first_diff(native["ids"], tokens)
    return dict(
        status="FAIL" if not finite or len(tokens) != 16 else "DIAGNOSTIC" if diff else "PASS",
        ids=ids,
        hf=tokens,
        revision=sha,
        finite=finite,
        native=native,
        first_difference=diff,
    )
