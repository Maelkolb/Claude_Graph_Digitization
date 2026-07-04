"""Curve extractors: LineFormer, DePlot, and Claude vision behind one interface."""

from .base import CurveExtractor, ExtractorFailure
from .registry import all_extractors, get_extractors

__all__ = ["CurveExtractor", "ExtractorFailure", "all_extractors", "get_extractors"]
