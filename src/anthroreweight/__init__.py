"""Nearest-neighbour reweighting of anthropometric data."""

from anthroreweight.core import ReweightResult, reweight
from anthroreweight.quantile import PercentileError, percentile_error, weighted_quantile
from anthroreweight.trim import trim_mask

__version__ = "0.1.0"

__all__ = [
    "PercentileError",
    "ReweightResult",
    "__version__",
    "percentile_error",
    "reweight",
    "trim_mask",
    "weighted_quantile",
]
