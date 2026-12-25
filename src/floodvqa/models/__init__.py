"""Model registry and unified Edge VQA model interfaces."""

from floodvqa.models.base import (
    BaseVQAModel,
    Prediction,
    build_model,
    list_registered_backends,
    register_model,
)

# Register built-in backends via side-effect imports
from floodvqa.models import fusion_baseline, hf_vlm, proposed_template, sanity, ultra_light  # noqa: F401

__all__ = [
    "BaseVQAModel",
    "Prediction",
    "build_model",
    "list_registered_backends",
    "register_model",
]
