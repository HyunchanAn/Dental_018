"""Dental_018: CBCT 3D orthodontic diagnosis engine (transverse, sagittal, vertical, asymmetry)."""

from .cephalometry_3d import Cephalometry3DResult, compute_3d_cephalometry, load_landmarks_json
from .transverse import MolarGeometry, TransverseAnalysisResult, analyze_transverse_from_labels
from .viz_transverse import export_transverse_coronal_qa

__all__ = [
    "Cephalometry3DResult",
    "MolarGeometry",
    "TransverseAnalysisResult",
    "analyze_transverse_from_labels",
    "compute_3d_cephalometry",
    "export_transverse_coronal_qa",
    "load_landmarks_json",
]
