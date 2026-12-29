"""A–D coverage and attribution checks, independent of the NPU runtime."""

from experiments.glm54_w import ablation_plan as ap
from experiments.glm54_w import capacity_report, measure, plan
from experiments.glm54_w import pure_plan as pure


def test_one_capture_for_all_four_masks():
    assert ap.select("v6") == ["pure"]
    assert ap.sessions("pure") == {"resident": ("off", "single", "packed", "padded")}
    warm = ap.engine_options("pure", "resident")
    assert warm["gpu_memory_utilization"] == 0.96
    assert warm["async_scheduling"] and warm["enable_expert_parallel"]
    assert not warm.get("num_gpu_blocks_override") and not warm.get("kv_cache_memory_bytes")
    assert warm["additional_config"]["rlt_ascend_prefill_row_padding"]
    assert len(pure.CAPTURES) == 8
    assert all(row[2] == 0 for row in pure.CAPTURES)
    assert [len(pure.layouts(a)) for a in pure.ARMS] == [0, 5, 8, 8]
    assert pure.layouts("packed") == pure.layouts("padded")
    assert len(measure.STAGES) * (len(pure.CAPTURES) + len(plan.SIZES)) == 56
    common = set.intersection(*(set(ap.cases("pure", a)) for a in pure.ARMS))
    assert common == {ap.W2, *(c.key for c in pure.SHARE)}
    assert all(ap.CASES[key].ignore_eos for key in ap.TOPICS["pure"].cases)
    assert not any(ap.followers(ap.CASES[k]) for k in ap.TOPICS["pure"].cases)


def test_same_work_and_prompt_permutation():
    prompts = {None: [[i] for i in range(256)], 1024: [[i] * 1024 for i in range(8)]}
    for case in pure.SHARE:
        assert ap.batch(case, prompts) == prompts[None][64:128]
    for case, lengths in pure.PROBES.items():
        assert tuple(map(len, ap.batch(case, prompts))) == lengths
        width, rows, _ = ap.target_layout(case.key)
        assert (case in pure.EXACT) == (sum(lengths) == width and rows == len(lengths))
    assert ap.batch(pure.THREE, prompts) == ap.batch(pure.REVERSE, prompts)[::-1]


def test_padding_attribution_excludes_single_suffix_and_mixed_fallback():
    counts = {
        "shape/prelude/padded/0/120/1/128x1d0": 20,
        "shape/prelude/row_split/3/120/1/-": 10,
        "shape/prelude/exact/0/128,128/2/256x2d0": 7,
        "shape/prelude/padded/0/108,138/2/256x2d0": 2,
        "shape/prelude/row_padded/0/105,118,164/3/512x4d0": 3,
        "shape/prelude/page/0/127,128/2/-": 1,
        "shape/core0/row_padded/0/105,118,164/3/512x4d0": 4,
    }
    issues = []
    assert capacity_report._pure_counts(counts, "padded", issues) == [7, 2, 3, 1, 10]
    assert not issues
    assert capacity_report._hits(counts, "pure", "padded") == [5, 4, 0, 0]
    capacity_report._pure_counts(counts, "packed", issues)
    assert "unexpected_multi_padding" in issues
    counts["shape/core1/exact/1/128/1/129x2d1"] = 1
    capacity_report._pure_counts(counts, "padded", issues)
    assert "non_fresh_replay" in issues


def test_permutation_preserves_prompt_identity():
    direct = [[[token, None, []]] for token in (41, 13, 4)]
    backward = list(reversed(direct))
    job = {
        "repeats": {
            pure.THREE.key: [{"rows": direct}] * 2,
            pure.REVERSE.key: [{"rows": backward}] * 2,
        }
    }
    assert capacity_report._permutation(job)["changed"] == 0
    backward[1] = [[20, None, []]]
    assert capacity_report._permutation(job)["first_token"] == 2
