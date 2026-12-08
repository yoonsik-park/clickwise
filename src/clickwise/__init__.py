"""ClickWise: a GUI grounding benchmark and methods for knowing not only where to click but also when not to click."""

from .data import Sample, load
from .methods import get_method, list_methods
from .models import get_model, list_models
from .runner import run
from .scoring import summarize as score

__version__ = "1.0.0"
__all__ = ["Sample", "get_method", "get_model", "list_methods", "list_models", "load", "run", "score"]
