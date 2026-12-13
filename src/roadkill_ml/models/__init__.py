# provide the RF, XGBoost and MLP model implementations through a shared registry.

from __future__ import annotations
from ..config import validate_model
from .common import extract_best_params
from .mlp import MLP
from .rf import RF
from .xgb import XGB


MODEL_REGISTRY = {
    "rf": RF,
    "xgb": XGB,
    "mlp": MLP,
}


def get_model(model: str):
    """instantiate the implementation registered for a validated classifier name."""
    model = validate_model(model)
    return MODEL_REGISTRY[model]()


__all__ = ["MLP", "RF", "XGB", "extract_best_params", "get_model"]
