"""Native Ascend MoE choices that are fixed for the lifetime of a stage graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def moe_capture_signature(config: Any) -> tuple[Any, ...]:
    """Include resolved settings in the existing pre-capture TP agreement.

    Ascend can normalize dispatch_ffn_combine and MegaMoE to the same integer.
    The availability bit and the shared-expert settings still have to agree.
    """
    return tuple(
        getattr(config, field, None)
        for field in (
            "enable_fused_mc2",
            "_megamoe_supported",
            "megamoe_shared_expert_fusion",
            "enable_shared_expert_dp",
            "multistream_overlap_shared_expert",
        )
    )


@dataclass(slots=True)
class CapturedMoE:
    """Snapshot only scalars from the native forward context, never tensors."""

    communication: str | None = None
    mega: bool | None = None

    def record(self, context: Any) -> None:
        method = getattr(context, "moe_comm_type", None)
        name = getattr(method, "name", method)
        mega = getattr(context, "use_mega_moe", None)
        self.communication = name if isinstance(name, str) else None
        self.mega = mega if isinstance(mega, bool) else None

    def stats(self) -> dict[str, str | int]:
        row: dict[str, str | int] = {}
        if self.communication is not None:
            row["moe_comm_type"] = self.communication
        if self.mega is not None:
            row["use_mega_moe"] = self.mega
        return row
