"""3D Cephalometric Analysis Engine (Sagittal, Vertical, and Facial Asymmetry).

Computes standard 3D skeletal orthodontic measurements from physical (mm)
3D anatomical landmarks (S, N, A, B, ANS, PNS, Pog, Me, Go_L/R, Po_L/R, Or_L/R).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class Cephalometry3DResult:
    """Quantitative 3D sagittal, vertical, and asymmetry skeletal measurements."""

    case_id: str
    # Sagittal (AP) relationships
    sna_deg: Optional[float] = None
    snb_deg: Optional[float] = None
    anb_deg: Optional[float] = None
    skeletal_class: Optional[str] = None
    # Vertical relationships
    sn_mp_deg: Optional[float] = None           # SN plane to Mandibular Plane (Go-Me)
    fma_deg: Optional[float] = None             # Frankfort Horizontal to Mandibular Plane
    anterior_facial_height_mm: Optional[float] = None   # N - Me
    posterior_facial_height_mm: Optional[float] = None  # S - Go_mid
    jarabak_ratio_pct: Optional[float] = None           # (PFH / AFH) * 100
    # Asymmetry relative to Midsagittal Plane (MSP)
    menton_deviation_mm: Optional[float] = None
    gonion_vertical_diff_mm: Optional[float] = None
    missing_landmarks: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "sagittal": {
                "sna_deg": _r(self.sna_deg),
                "snb_deg": _r(self.snb_deg),
                "anb_deg": _r(self.anb_deg),
                "skeletal_class": self.skeletal_class,
            },
            "vertical": {
                "sn_mp_deg": _r(self.sn_mp_deg),
                "fma_deg": _r(self.fma_deg),
                "anterior_facial_height_mm": _r(self.anterior_facial_height_mm),
                "posterior_facial_height_mm": _r(self.posterior_facial_height_mm),
                "jarabak_ratio_pct": _r(self.jarabak_ratio_pct),
            },
            "asymmetry": {
                "menton_deviation_mm": _r(self.menton_deviation_mm),
                "gonion_vertical_diff_mm": _r(self.gonion_vertical_diff_mm),
            },
            "missing_landmarks": list(self.missing_landmarks),
        }


def _r(v: Optional[float]) -> Optional[float]:
    return round(float(v), 2) if v is not None else None


def _angle_between_vectors_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute angle in degrees in [0, 180] between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cos_theta)))


def _plane_normal(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Return unit normal of plane defined by three non-collinear 3D points."""
    normal = np.cross(p2 - p1, p3 - p1)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        raise ValueError("Collinear landmarks cannot define a 3D reference plane.")
    return normal / norm


def compute_3d_cephalometry(
    landmarks_mm: Dict[str, Tuple[float, float, float]],
    case_id: str = "cbct_case",
) -> Cephalometry3DResult:
    """Compute 3D sagittal, vertical, and asymmetry cephalometric metrics from landmarks."""
    pts = {k: np.asarray(v, dtype=np.float64) for k, v in landmarks_mm.items()}
    res = Cephalometry3DResult(case_id=case_id)

    def _has(*keys: str) -> bool:
        return all(k in pts for k in keys)

    # 1. Sagittal: SNA, SNB, ANB
    if _has("S", "N", "A"):
        res.sna_deg = _angle_between_vectors_deg(pts["S"] - pts["N"], pts["A"] - pts["N"])
    else:
        res.missing_landmarks.append("SNA(S,N,A)")

    if _has("S", "N", "B"):
        res.snb_deg = _angle_between_vectors_deg(pts["S"] - pts["N"], pts["B"] - pts["N"])
    else:
        res.missing_landmarks.append("SNB(S,N,B)")

    if res.sna_deg is not None and res.snb_deg is not None:
        res.anb_deg = res.sna_deg - res.snb_deg
        if res.anb_deg > 4.0:
            res.skeletal_class = "Skeletal Class II"
        elif res.anb_deg < 0.0:
            res.skeletal_class = "Skeletal Class III"
        else:
            res.skeletal_class = "Skeletal Class I"

    # Bilateral Gonion midpoint
    go_mid: Optional[np.ndarray] = None
    if _has("Go_L", "Go_R"):
        go_mid = 0.5 * (pts["Go_L"] + pts["Go_R"])
    elif "Go" in pts:
        go_mid = pts["Go"]

    # 2. Vertical: SN-MP, FMA, Jarabak ratio
    if _has("S", "N", "Me") and go_mid is not None:
        sn_vec = pts["N"] - pts["S"]
        mp_vec = pts["Me"] - go_mid
        ang = _angle_between_vectors_deg(sn_vec, mp_vec)
        res.sn_mp_deg = min(ang, 180.0 - ang)

        afh = float(np.linalg.norm(pts["N"] - pts["Me"]))
        pfh = float(np.linalg.norm(pts["S"] - go_mid))
        res.anterior_facial_height_mm = afh
        res.posterior_facial_height_mm = pfh
        res.jarabak_ratio_pct = (pfh / max(afh, 1e-6)) * 100.0

    # FH plane (Po_L, Po_R, Or_mid) vs Mandibular plane (Go_L, Go_R, Me)
    if _has("Po_L", "Po_R", "Go_L", "Go_R", "Me") and (_has("Or_L", "Or_R") or "Or" in pts):
        or_pt = 0.5 * (pts["Or_L"] + pts["Or_R"]) if _has("Or_L", "Or_R") else pts["Or"]
        fh_n = _plane_normal(pts["Po_L"], pts["Po_R"], or_pt)
        mp_n = _plane_normal(pts["Go_L"], pts["Go_R"], pts["Me"])
        ang = _angle_between_vectors_deg(fh_n, mp_n)
        res.fma_deg = min(ang, 180.0 - ang)

        # 3. Asymmetry: Midsagittal Plane (MSP) perpendicular to FH passing through N and S (or Ba)
        if _has("N", "S"):
            sn_proj = (pts["N"] - pts["S"]) - np.dot(pts["N"] - pts["S"], fh_n) * fh_n
            msp_n = np.cross(fh_n, sn_proj)
            msp_norm = float(np.linalg.norm(msp_n))
            if msp_norm > 1e-9:
                msp_n = msp_n / msp_norm
                res.menton_deviation_mm = abs(float(np.dot(pts["Me"] - pts["N"], msp_n)))
        # Vertical Gonion difference along FH normal
        res.gonion_vertical_diff_mm = abs(float(np.dot(pts["Go_L"] - pts["Go_R"], fh_n)))

    return res


def load_landmarks_json(path: Union[str, Path]) -> Dict[str, Tuple[float, float, float]]:
    """Load 3D landmarks dictionary from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in data.items()}
