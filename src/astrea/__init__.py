"""ASTREA package. Import model classes explicitly to load ML dependencies."""
__all__ = ["AstreaConfig", "AstreaPreTrainedModel", "AstreaModel", "AstreaForCausalLM"]

def __getattr__(name):
    if name == "AstreaConfig":
        from .configuration_astrea import AstreaConfig
        return AstreaConfig
    if name in __all__:
        from . import modeling_astrea
        return getattr(modeling_astrea, name)
    raise AttributeError(name)
