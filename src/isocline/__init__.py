"""Isocline: Zero-tuning donor-aware continuous single-cell and bulk differential expression."""
from .api import bulk, de, IsoclineResult

__version__ = "0.3.1"
__all__ = ["bulk", "de", "IsoclineResult", "__version__"]
