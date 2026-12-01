"""Replay one real single-request prefix HIT. Uses torch/torch_npu without loading RLT."""

import argparse
import json
from pathlib import Path

import torch

if __package__:
    from . import w4_fia_replay as ops
else:
    import w4_fia_replay as ops


@torch.inference_mode()
def replay(frozen, op, device):
    spec = frozen["spec"]
    (seq,) = frozen["seqs"]
    (r,) = spec["ranges"]
    if not (
        r["request"] in ("target-0", "second-0")
        and r["start"] > 0
        and r["end"] == len(seq["k"]) == len(seq["v"])
        and r["end"] - r["start"] == len(seq["q"]) > 1
    ):
        raise ValueError("expected one frozen real prefix HIT")
    pools = [
        torch.empty(spec["view"]["shape"], device=device, dtype=torch.bfloat16) for _ in range(2)
    ]
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).to(device)
    (fia,) = ops.operator(op, [seq], pools, spec, mask)
    (sdpa,) = ops.sdpa([seq], device)
    ref = ops.reference(seq)
    return dict(
        scope="single frozen HIT, first layer of first loop",
        spec=spec,
        qkv_sha={k: ops.sha(seq[k]) for k in ("q", "k", "v")},
        atol=ops.ATOL,
        rtol=ops.RTOL,
        fia_fp64=ops.metric(fia, ref),
        sdpa_fp64=ops.metric(sdpa, ref),
        fia_sdpa=ops.metric(fia, sdpa),
        reproduced={k: ops.sha(x) == ops.sha(frozen[k]) for k, x in (("fia", fia), ("sdpa", sdpa))},
        recorded_sdpa_sha=ops.sha(frozen["sdpa"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("call_pt", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    import torch_npu

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    frozen = torch.load(args.call_pt, weights_only=True, map_location="cpu")
    result = replay(frozen, torch_npu.npu_fused_infer_attention_score, "npu:0")
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
