"""
Medical Image Analysis Package
Deep learning for medical imaging: classification, segmentation, and anomaly detection.
"""

from .analyzer import MedicalImageAnalyzer
from .classifier import XRayClassifier, create_classifier
from .segmentation import UNetSegmenter, DiceLoss
from .explainability import GradCAMExplainer
from .dicom_utils import DicomLoader, apply_window_level

__version__ = "1.0.0"

__all__ = [
    "MedicalImageAnalyzer",
    "XRayClassifier",
    "create_classifier",
    "UNetSegmenter",
    "DiceLoss",
    "GradCAMExplainer",
    "DicomLoader",
    "apply_window_level",
]
