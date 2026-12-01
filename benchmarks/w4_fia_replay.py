"""Replay a Phase2.2 W4 operator without RLT, using torch and torch_npu only."""

import argparse
import hashlib
import json
import math
import os
from itertools import accumulate
from pathlib import Path

import torch
from torch.nn import functional as F

ATOL, RTOL = 0.016, 0.02  # ascend_paged_prefill_probe.py, unchanged
SEED = 797543261


def sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().data).hexdigest()


def metric(x, y):
    if x.shape != y.shape:
        raise ValueError(f"comparison shapes differ: {x.shape}, {y.shape}")
    a, b = x.detach().cpu().double(), y.detach().cpu().double()
    finite = torch.isfinite(a) & torch.isfinite(b)
    diff = (a - b).abs()
    bad = ~finite | (diff > ATOL + RTOL * b.abs())
    result = dict(
        bitwise_equal=x.dtype == y.dtype and sha(x) == sha(y),
        bad=int(bad.sum()),
        elements=a.numel(),
        nan=[int(t.isnan().sum()) for t in (a, b)],
        inf=[int(t.isinf().sum()) for t in (a, b)],
    )
    if finite.all():
        idx = torch.unravel_index(diff.argmax(), a.shape)
        err, norm = diff.norm().item(), b.norm().item()
        result.update(
            max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),
            rmse=float(diff.square().mean().sqrt()),
            relative_l2=err / norm if norm else None,
            cosine=float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
            max_error_index=[int(i) for i in idx],
        )
    return result


def reference(seq):
    """Explicit CPU FP64 with a right-aligned mask. Bound temporary score memory by Q tiling."""
    q, k, v = (seq[key].double().transpose(0, 1) for key in ("q", "k", "v"))
    start = k.size(1) - q.size(1)
    keys = torch.arange(k.size(1))
    out = []
    for lo in range(0, q.size(1), 32):
        rows = q[:, lo : lo + 32]
        visible = keys[None, :] <= (start + lo + torch.arange(rows.size(1)))[:, None]
        scores = (rows @ k.transpose(1, 2)) * (q.size(-1) ** -0.5)
        out.append((scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v).transpose(0, 1))
    return torch.cat(out)


def sdpa(seqs, device):
    # W4 legacy _forward: one BNSD call per sequence for heterogeneous/continuation
    # batches. An all-initial rectangular grid follows _batched_prefill instead.
    def bnsd(s, key):
        return s[key].to(device).transpose(0, 1).contiguous()

    if len({(len(s["q"]), len(s["k"])) for s in seqs}) == 1 and len(seqs[0]["q"]) == len(
        seqs[0]["k"]
    ):
        q, k, v = [torch.stack([bnsd(s, key) for s in seqs]) for key in ("q", "k", "v")]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return [t.transpose(0, 1).cpu() for t in out]
    outs = []
    for s in seqs:
        q, k, v = [bnsd(s, key).unsqueeze(0) for key in ("q", "k", "v")]
        m, n = len(s["q"]), len(s["k"])
        mask = (
            None
            if m == n
            else (
                torch.arange(n, device=device)[None, :]
                <= (n - m + torch.arange(m, device=device))[:, None]
            )
        )
        outs.append(
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=m == n)
            .squeeze(0)
            .transpose(0, 1)
            .cpu()
        )
    return outs


def variants(seqs, target, pool_shape):
    yield "original", seqs, target
    yield "single", [seqs[target]], 0
    shift = 1
    yield "rotate", seqs[shift:] + seqs[:shift], (target - shift) % len(seqs)
    yield "duplicate", seqs + [seqs[target]], target
    # Preserve target tensors and page numbers; change only companions.
    shorter = []
    for i, s in enumerate(seqs):
        n = len(s["q"])
        if i != target and n > 1:
            kv = max(1, len(s["k"]) - 16)
            s = dict(s, q=s["q"][: min(n - 1, kv)], k=s["k"][:kv], v=s["v"][:kv])
        shorter.append(s)
    yield "other_lengths", shorter, target
    yield (
        "other_values",
        [
            s if i == target else dict(s, q=-s["q"], k=-s["k"], v=-s["v"])
            for i, s in enumerate(seqs)
        ],
        target,
    )
    blocks, layers = pool_shape[:2]

    def permute(j):
        block, layer = divmod(j, layers)
        return (blocks - 1 - block) * layers + layer

    yield (
        "page_permutation",
        [dict(s, table=[permute(j) for j in s["table"]]) for s in seqs],
        target,
    )


def operator(op, seqs, pools, spec, mask, *, paged=True, precise=0, pad_test=False):
    device = pools[0].device
    qs = [len(s["q"]) for s in seqs]
    lens = [len(s["k"]) for s in seqs]
    q = torch.cat([s["q"] for s in seqs]).to(device)
    args = dict(
        spec["params"],
        actual_seq_lengths=list(accumulate(qs)),
        inner_precise=precise,
        atten_mask=mask,
    )
    if paged:
        tables = [list(s["table"]) for s in seqs]
        active = {j for s in seqs for j in s["table"][: math.ceil(len(s["k"]) / 16)]}
        spare = next(i for i in range(len(pools[0])) if i not in active) if pad_test else None
        for s, t in zip(seqs, tables, strict=True):
            n = len(s["k"])
            count = math.ceil(n / 16)
            if pad_test:
                t[count:] = [spare] * (len(t) - count)
            ids = torch.tensor(t[:count], device=device)
            for pool, key in zip(pools, ("k", "v"), strict=True):
                data = s[key].to(device).reshape(n, -1)
                values = data.new_full((count * 16, data.size(1)), 43 if pad_test else 0)
                values[:n] = data
                pool.index_copy_(0, ids, values.reshape(count, 16, -1))
        # Initialize also the inaccessible table entries, without filling the whole pool.
        unused = sorted({j for row in tables for j in row} - active)
        if unused:
            indices = torch.tensor(unused, device=device)
            for pool in pools:
                pool.index_fill_(0, indices, 43 if pad_test else 0)
        k, v = pools
        args.update(
            block_table=torch.tensor(tables, dtype=torch.int32, device=device),
            actual_seq_lengths_kv=lens,
        )
    else:
        k, v = [torch.cat([s[key] for s in seqs]).to(device) for key in ("k", "v")]
        args.pop("block_size")
        args["actual_seq_lengths_kv"] = list(accumulate(lens))
    out, _ = op(q, k, v, **args)
    return [x.cpu() for x in out.split(qs)]


def fixture(spec, frozen):
    if frozen is not None:
        data = torch.load(frozen, map_location="cpu", weights_only=True)
        if data["spec"] != spec:
            raise ValueError("fixture does not match the selected call")
        return data["seqs"], data
    rng = torch.Generator().manual_seed(SEED)

    def rand(n):
        return torch.randn(n, 16, 128, generator=rng).to(torch.bfloat16)

    return [
        dict(q=rand(r["end"] - r["start"]), k=rand(r["end"]), v=rand(r["end"]), table=t)
        for r, t in zip(spec["ranges"], spec["mapped_table"], strict=True)
    ], None


@torch.inference_mode()
def replay(spec, seqs, captured, op, device, extra_precision=None):
    shape = tuple(spec["view"]["shape"])
    pools = [torch.empty(shape, device=device, dtype=torch.bfloat16) for _ in range(2)]
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).to(device)
    target = spec["target_index"]
    ref = reference(seqs[target])
    evidence = {}
    frozen_sha = {k: sha(seqs[target][k]) for k in ("q", "k", "v")}
    for name, group, index in variants(seqs, target, spec["pool"]["shape"]):
        fia = operator(op, group, pools, spec, mask)
        legacy = sdpa(group, device)
        f, s = fia[index], legacy[index]
        row = dict(fia_ref=metric(f, ref), sdpa_ref=metric(s, ref), fia_sdpa=metric(f, s))
        if any(sha(group[index][k]) != v for k, v in frozen_sha.items()):
            raise ValueError(f"target input changed in {name}")
        row.update(
            target_index=index,
            target_sha=frozen_sha,
            lengths=[[len(s["q"]), len(s["k"])] for s in group],
        )
        if name == "original":
            refs = [ref if i == index else reference(s) for i, s in enumerate(group)]
            row["per_sequence"] = [
                dict(request=r["request"], fia=metric(fv, rv), sdpa=metric(sv, rv))
                for r, fv, sv, rv in zip(spec["ranges"], fia, legacy, refs, strict=True)
            ]
            row["vs_reference_rounded_bf16"] = dict(
                fia=metric(f, ref.bfloat16()), sdpa=metric(s, ref.bfloat16())
            )
            first_f, first_s = f, s
            row["fia_repeat"] = metric(operator(op, group, pools, spec, mask)[index], f)
            row["sdpa_repeat"] = metric(sdpa(group, device)[index], s)
            if captured:
                row["reproduces_recorded_fia"] = sha(torch.cat(fia)) == sha(captured["fia"])
                row["reproduces_recorded_sdpa"] = sha(torch.cat(legacy)) == sha(captured["sdpa"])
        else:
            row.update(fia_vs_original=metric(f, first_f), sdpa_vs_original=metric(s, first_s))
        if name == "other_lengths":
            shorter = group
        if name == "duplicate":
            row.update(fia_duplicate=metric(f, fia[-1]), sdpa_duplicate=metric(s, legacy[-1]))
        evidence[name] = row

    padding_group = seqs if any(len(s["table"]) * 16 > len(s["k"]) for s in seqs) else shorter
    has_padding = any(len(s["table"]) * 16 > len(s["k"]) for s in padding_group)
    if has_padding:
        base = operator(op, padding_group, pools, spec, mask)
        poisoned = operator(op, padding_group, pools, spec, mask, pad_test=True)
        evidence["padding_poison"] = dict(
            geometry="original" if padding_group is seqs else "shorter_companions",
            comparison=metric(torch.cat(poisoned), torch.cat(base)),
        )
    else:
        evidence["padding_poison"] = {"tested": False, "reason": "no inaccessible slots"}

    # Perturb future V only. Row zero may see through K-Q inclusive, never K-Q+1.
    s = seqs[target]
    start = len(s["k"]) - len(s["q"])
    changed = s["v"].clone()
    changed[start + 1 :] += 8
    group = list(seqs)
    group[target] = dict(s, v=changed)
    causal = operator(op, group, pools, spec, mask)[target]
    evidence["right_alignment"] = dict(
        first_row_future_perturbation=metric(causal[:1], first_f[:1])
    )
    changed = s["v"].clone()
    changed[start:] += 8
    group[target] = dict(s, v=changed)
    visible = operator(op, group, pools, spec, mask)[target]
    evidence["right_alignment"]["first_row_boundary_vs_ref"] = metric(
        visible[:1], reference(group[target])[:1]
    )
    if extra_precision is not None:
        evidence["optional_inner_precise"] = metric(
            operator(op, seqs, pools, spec, mask, precise=extra_precision)[target], ref
        )
    # Run the optional nonpaged interface after all required paged measurements.
    try:
        dense = operator(op, seqs, pools, spec, mask, paged=False)[target]
        evidence["original"]["nonpaged_ref"] = metric(dense, ref)
    except (RuntimeError, TypeError, NotImplementedError) as exc:
        evidence["original"]["nonpaged_call_error"] = str(exc)
    return evidence


def classify(report):
    rows = report["results"]
    original = rows["original"]
    if report["source"] == "frozen" and not all(
        original[k] for k in ("reproduces_recorded_fia", "reproduces_recorded_sdpa")
    ):
        return "captured_outputs_not_reproduced", []
    if not all(original[k]["bitwise_equal"] for k in ("fia_repeat", "sdpa_repeat")):
        return "repeatability_unresolved", []
    findings = []
    for seq in original["per_sequence"]:
        for path in ("fia", "sdpa"):
            if seq[path]["bad"]:
                findings.append(f"original.{seq['request']}.{path}")
    for name, row in rows.items():
        for k in (
            "fia_ref",
            "sdpa_ref",
            "nonpaged_ref",
            "fia_vs_original",
            "sdpa_vs_original",
            "fia_duplicate",
            "sdpa_duplicate",
        ):
            if k in row and row[k]["bad"]:
                findings.append(f"{name}.{k}")
    for name, key in (
        ("padding_poison", "comparison"),
        ("right_alignment", "first_row_future_perturbation"),
        ("right_alignment", "first_row_boundary_vs_ref"),
    ):
        item = rows[name].get(key)
        if item and item["bad"]:
            findings.append(f"{name}.{key}")
    return ("standalone_discrepancy_for_review" if findings else "within_probe_tolerance"), findings


def issue_draft(report, path):
    # This is a local draft for human review; a report may implicate either path.
    if report["classification"] != "standalone_discrepancy_for_review":
        return
    spec = report["spec"]
    cmd = "python w4_fia_replay.py --spec call.json --out replay.json"
    if report["source"] == "frozen":
        cmd += " --frozen call.pt"
    lines = [
        "# W4 packed BF16 attention numerical reproduction",
        "",
        "Independent operator replay on " + report["environment"]["chip"] + ".",
        "",
        "Operator: `torch_npu.npu_fused_infer_attention_score`. The SDPA control uses Torch SDPA. "
        "CPU FP64 evaluates the same BF16 inputs with an explicit right-aligned mask.",
        "",
        "## Reproduction",
        "",
        "```sh",
        cmd,
        "```",
        "",
        "Attach call.json and replay.json. Frozen replay also needs the reviewed tensor sample.",
        "",
        "## Observations",
        "",
        *["- " + name for name in report["findings"]],
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(
            dict(
                environment=report["environment"],
                params=spec["params"],
                q_ends=spec["actual_seq_lengths"],
                kv_lengths=spec["actual_seq_lengths_kv"],
                atol=ATOL,
                rtol=RTOL,
            ),
            indent=2,
        ),
        "```",
        "",
        "The roles of the operator and model in the token flip require further evaluation.",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--frozen", type=Path, help="omit to try a public seeded random fixture")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inner-precise", type=int)
    p.add_argument(
        "--issue-draft",
        type=Path,
        help="write a local draft only for a reproducible out-of-tolerance result",
    )
    args = p.parse_args()
    import torch_npu
    from torch_npu.utils.collect_env import get_cann_version

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    spec = json.loads(args.spec.read_text())
    seqs, captured = fixture(spec, args.frozen)
    env = dict(
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=str(get_cann_version()),
        chip=torch.npu.get_device_name(0),
        physical=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        hf32=False,
    )
    rows = replay(
        spec, seqs, captured, torch_npu.npu_fused_infer_attention_score, "npu:0", args.inner_precise
    )
    report = dict(
        source="frozen" if captured else "seeded_random",
        seed=SEED,
        operator="torch_npu.npu_fused_infer_attention_score",
        environment=env,
        spec=spec,
        atol=ATOL,
        rtol=RTOL,
        results=rows,
    )
    report["classification"], report["findings"] = classify(report)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.issue_draft:
        issue_draft(report, args.issue_draft)
    print(args.out)


if __name__ == "__main__":
    main()
