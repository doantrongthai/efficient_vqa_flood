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
    edge_single_stage,
    floodgraph_eq,
    floodgraph_hr,
    floodgraph_nano,
    floodproto_edge,
    fusion_baseline,
    hf_vlm,
    official_baselines,
    proposed_template,
    sanity,
    ultra_light,
)

__all__ = [
    "BaseVQAModel",
    "Prediction",
    "build_model",
    "list_registered_backends",
    "register_model",
]
