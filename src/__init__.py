"""
Trash Detection AI - Classificatore di rifiuti basato su AI.

Questo modulo fornisce strumenti per classificare immagini di rifiuti
e determinare il corretto bidone per lo smaltimento.
"""

from .classifier import WasteClassifier, ClassificationResult
from .bin_mapper import BinMapper, BinInfo
from .preprocessor import ImagePreprocessor

__version__ = "1.0.0"
__all__ = [
    "WasteClassifier",
    "ClassificationResult",
    "BinMapper",
    "BinInfo",
    "ImagePreprocessor",
]
