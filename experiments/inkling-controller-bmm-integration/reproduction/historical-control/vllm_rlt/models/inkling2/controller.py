"""Instance-local Inkling controller adaptation for the pinned vLLM loop model."""

from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, blend_rms_norm, pair_rms_norm

from vllm_rlt.ops.batch_invariant_bmm import bmm_batch_invariant

logger = init_logger(__name__)


def _batch_invariant_blend(self, streams, dest, message, norm_weight, norm_eps):
    pair = pair_rms_norm(dest, message)
    hidden = bmm_batch_invariant(pair, self.controller_down[streams].transpose(1, 2))
    gain_forget = torch.bmm(
        hidden, self.controller_gain_forget[streams].transpose(1, 2), out_dtype=torch.float32
    )
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


def configure_model_controllers(model, device):
    if model.loop_core != range(6, 18):
        raise ValueError("Unsupported Inkling loop core")
    layers = [model.layers[i] for i in model.loop_core]
    for layer in layers:
        if type(layer) is not Inkling2LoopDecoderLayer:
            raise ValueError("Unexpected Inkling loop core layer")
        override = vars(layer).get("blend")
        if "blend" in vars(layer) and not (
            isinstance(override, MethodType)
            and override.__self__ is layer
            and override.__func__ is _batch_invariant_blend
        ):
            raise ValueError("Conflicting instance-level Inkling blend override")
        for weight, shape in (
            (layer.controller_down, (4, 64, 4608)),
            (layer.controller_gain_forget, (4, 4608, 64)),
        ):
            if weight.shape != shape or weight.dtype != torch.bfloat16 or weight.device != device:
                raise ValueError("Incompatible Inkling controller weights")
    for layer in layers:
        if "blend" not in vars(layer):
            layer.__class__ = ArchivedBlendLayer
    logger.info("Configured %d Inkling controllers with vLLM #69655 BI BMM", len(layers))

from vllm.models.inkling2.nvidia.loop import sm12x_bf16_ll_gemm,use_sm12x_bf16_ll_gemm
from bi69655 import bmm_batch_invariant as controller_down_bmm
class ArchivedBlendLayer(Inkling2LoopDecoderLayer):
    def blend(self, streams: slice, dest: torch.Tensor, message: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float) -> torch.Tensor:
        """The `streams` controllers on fp32 `(S, T, D)` `dest` (may
            broadcast over streams) and `message`, each output RMS-normalized
            with its row of `norm_weight` `(S, D)`: bf16 `(S, T, D)`."""
        pair = pair_rms_norm(dest, message)
        down = self.controller_down[streams]
        up = self.controller_gain_forget[streams]
        if use_sm12x_bf16_ll_gemm(pair, down):
            hidden = sm12x_bf16_ll_gemm(pair, down)
            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)
        else:
            hidden = controller_down_bmm(pair, down.transpose(1, 2))
            gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)
