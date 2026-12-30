"""Static inspection inside glm54. No torch import and no model load."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def inspect(root, cann_ops):
    def source(name):
        path = root / name
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    config = source("ascend_config.py")
    ctx = source("ascend_forward_context.py")
    caps = dict(
        shared="multistream_overlap_shared_expert" in config,
        fused="enable_fused_mc2" in config,
        cann_ops_transformer=cann_ops,
        mega_config="_megamoe_supported" in config,
        mega_route="use_mega_moe" in ctx and "FUSED_MC2" in ctx,
        shared_fusion_option="megamoe_shared_expert_fusion" in config,
    )
    caps["mega"] = all(
        caps[k] for k in ("fused", "cann_ops_transformer", "mega_config", "mega_route")
    )
    return caps


if __name__ == "__main__":
    spec = importlib.util.find_spec("vllm_ascend")
    if not spec or not spec.submodule_search_locations:
        raise SystemExit("vllm_ascend not installed")
    path = Path(next(iter(spec.submodule_search_locations)))
    print(json.dumps(inspect(path, importlib.util.find_spec("cann_ops_transformer") is not None)))
