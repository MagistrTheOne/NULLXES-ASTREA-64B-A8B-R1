from .configuration_astrea import AstreaConfig
from .modeling_astrea import (
    AstreaForCausalLM,
    AstreaModel,
    AstreaPreTrainedModel,
)

try:
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    AutoConfig.register("astrea", AstreaConfig)
    AutoModel.register(AstreaConfig, AstreaModel)
    AutoModelForCausalLM.register(AstreaConfig, AstreaForCausalLM)
except ImportError:
    pass

__all__ = [
    "AstreaConfig",
    "AstreaPreTrainedModel",
    "AstreaModel",
    "AstreaForCausalLM",
]
