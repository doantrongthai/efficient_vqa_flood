"""Model registry and unified Edge VQA model interfaces."""

from floodvqa.models.base import (
    BaseVQAModel,
    Prediction,
    build_model,
    list_registered_backends,
    register_model,
)

# Register built-in backends via side-effect imports
from floodvqa.models import (  # noqa: F401
    floodgraph_hr,
    hf_vlm,
    official_baselines,
    sanity,
)

__all__ = [
    "BaseVQAModel",
    "Prediction",
    "build_model",
    "list_registered_backends",
    "register_model",
]
