"""vLLM general plugin entry point."""


def register() -> None:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.ascend_patch import patch_ascend_additional_config
    from vllm_rlt.compat.dp_patch import patch_dp_engine_core
    from vllm_rlt.compat.request_patch import replace_request_class
    from vllm_rlt.models.arloop.config import ARLoopConfig
    from vllm_rlt.models.ouro_config import OuroConfig

    patch_ascend_additional_config()
    patch_dp_engine_core()
    replace_request_class()
    AutoConfig.register("arloop", ARLoopConfig, exist_ok=True)
    AutoConfig.register("ouro", OuroConfig, exist_ok=True)
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model("DoryForCausalLM", "vllm_rlt.models.dory:LoopDoryForCausalLM")
    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_rlt.models.looped_qwen35.model:LoopQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "ARLoopForCausalLM",
        "vllm_rlt.models.arloop.model:LoopARLoopForCausalLM",
    )
    register_glm_models()


def register_glm_models() -> None:
    """Select lazy targets so platform-specific model imports stay isolated."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.platforms import current_platform

    module = "npu_model" if getattr(current_platform, "device_type", None) == "npu" else "model"
    ModelRegistry.register_model(
        "GlmLoopForCausalLM",
        f"vllm_rlt.models.glm_loop.{module}:LoopGlmForCausalLM",
    )
    ModelRegistry.register_model(
        "GlmLoopForConditionalGeneration",
        f"vllm_rlt.models.glm_loop.{module}:LoopGlmForConditionalGeneration",
    )
