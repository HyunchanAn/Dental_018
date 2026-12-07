"""CBCT 3D Transverse Orthodontic Analysis (Yonsei CR-based & Penn Basal Bone Analysis).

Computes maxillary vs mandibular transverse widths and molar buccolingual
inclinations directly from 3D dental segmentation label volumes (Dental_017 output).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import SimpleITK as sitk

# Label IDs matching TotalSegmentator (--task teeth) & Dental_017
LABEL_LOWER_JAW = 1
LABEL_UPPER_JAW = 2
LABEL_FDI_16 = 16
LABEL_FDI_26 = 24
LABEL_FDI_36 = 32
LABEL_FDI_46 = 40


@dataclass
class MolarGeometry:
    """3D anatomical axes and reference landmarks for a first molar."""

    fdi: int
    crown_center_mm: Tuple[float, float, float]
    furcation_cr_mm: Tuple[float, float, float]
    apex_center_mm: Tuple[float, float, float]
    long_axis_unit: Tuple[float, float, float]  # pointing root -> crown
    buccolingual_inclination_deg: float         # positive = buccal crown tip, negative = lingual/palatal
    voxel_count: int


@dataclass
class TransverseAnalysisResult:
    """Quantitative CBCT transverse discrepancy report."""

    case_id: str
    # Yonsei CBCT Transverse Analysis (First molar CR / furcation width)
    mx_cr_width_mm: Optional[float]
    md_cr_width_mm: Optional[float]
    yonsei_diff_mm: Optional[float]             # mx_cr - md_cr (norm approx -0.39 +/- 1.87 mm)
    # Penn CBCT Transverse Analysis (Basal bone lateral cortex width at molar level)
    mx_basal_width_mm: Optional[float]
    md_basal_width_mm: Optional[float]
    penn_diff_mm: Optional[float]               # mx_basal - md_basal (norm approx +5.0 mm)
    # Dental arch intermolar crown width
    mx_crown_width_mm: Optional[float]
    md_crown_width_mm: Optional[float]
    crown_diff_mm: Optional[float]
    # Measurement reference points in physical mm for visualization
    mx_basal_points_mm: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    md_basal_points_mm: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    molars: Dict[int, MolarGeometry] = field(default_factory=dict)
    clinical_interpretation: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "yonsei_transverse": {
                "mx_cr_width_mm": _r(self.mx_cr_width_mm),
                "md_cr_width_mm": _r(self.md_cr_width_mm),
                "diff_mx_minus_md_mm": _r(self.yonsei_diff_mm),
                "reference_norm_mm": "-0.39 +/- 1.87",
            },
            "penn_basal_transverse": {
                "mx_basal_width_mm": _r(self.mx_basal_width_mm),
                "md_basal_width_mm": _r(self.md_basal_width_mm),
                "diff_mx_minus_md_mm": _r(self.penn_diff_mm),
                "reference_norm_mm": "+5.0 (Mx > Md)",
            },
            "dental_intermolar_crown": {
                "mx_crown_width_mm": _r(self.mx_crown_width_mm),
                "md_crown_width_mm": _r(self.md_crown_width_mm),
                "diff_mx_minus_md_mm": _r(self.crown_diff_mm),
            },
            "molar_inclinations_deg": {
                str(fdi): {
                    "buccolingual_deg": round(m.buccolingual_inclination_deg, 2),
                    "crown_center_mm": [round(v, 2) for v in m.crown_center_mm],
                    "furcation_cr_mm": [round(v, 2) for v in m.furcation_cr_mm],
                    "apex_center_mm": [round(v, 2) for v in m.apex_center_mm],
                    "voxel_count": m.voxel_count,
                }
                for fdi, m in sorted(self.molars.items())
            },
            "clinical_interpretation": list(self.clinical_interpretation),
            "warnings": list(self.warnings),
        }


def _r(val: Optional[float]) -> Optional[float]:
    return round(float(val), 2) if val is not None else None


def _voxels_to_physical_mm(sitk_img: sitk.Image, zyx_indices: np.ndarray) -> np.ndarray:
    """Convert (N, 3) ZYX voxel indices to physical (N, 3) XYZ mm coordinates."""
    spacing = np.asarray(sitk_img.GetSpacing(), dtype=np.float64)        # (sx, sy, sz)
    origin = np.asarray(sitk_img.GetOrigin(), dtype=np.float64)          # (ox, oy, oz)
    direction = np.asarray(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)

    # Convert ZYX -> XYZ index order
    xyz_idx = zyx_indices[:, [2, 1, 0]].astype(np.float64)
    scaled = xyz_idx * spacing[None, :]
    return origin[None, :] + (scaled @ direction.T)


def _compute_molar_geometry(
    sitk_img: sitk.Image,
    label_arr: np.ndarray,
    label_id: int,
    fdi: int,
    is_upper: bool,
    arch_center_x_mm: float,
) -> Optional[MolarGeometry]:
    """Compute crown center, furcation CR proxy, apex center, and buccolingual inclination."""
    zyx = np.argwhere(label_arr == label_id)
    if len(zyx) < 100:
        return None

    pts = _voxels_to_physical_mm(sitk_img, zyx)

    # PCA principal axis (longest dimension of tooth = root-to-crown axis)
    mean_pt = pts.mean(axis=0)
    centered = pts - mean_pt
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]

    # Orient axis from root -> crown:
    # For upper teeth, crown is inferior (lower Z); for lower teeth, crown is superior (higher Z).
    if is_upper and axis[2] > 0:
        axis = -axis
    elif (not is_upper) and axis[2] < 0:
        axis = -axis

    # Project all tooth voxels along the root-to-crown axis
    proj = centered @ axis
    p_min, p_max = np.percentile(proj, [2, 98])
    span = max(p_max - p_min, 1e-6)

    # Crown region: top 25% along root->crown axis
    crown_pts = pts[proj >= (p_min + 0.72 * span)]
    # Furcation / CR region: middle-root junction (~45%-60% from apex toward crown)
    cr_pts = pts[(proj >= (p_min + 0.42 * span)) & (proj <= (p_min + 0.62 * span))]
    # Apex region: bottom 15% along root->crown axis
    apex_pts = pts[proj <= (p_min + 0.18 * span)]

    crown_c = crown_pts.mean(axis=0) if len(crown_pts) > 0 else mean_pt
    cr_c = cr_pts.mean(axis=0) if len(cr_pts) > 0 else mean_pt
    apex_c = apex_pts.mean(axis=0) if len(apex_pts) > 0 else mean_pt

    # Coronal-plane buccolingual inclination relative to vertical (Z) axis:
    # Lateral direction points away from arch_center_x_mm (buccal = outward in X)
    buccal_sign = 1.0 if (crown_c[0] - arch_center_x_mm) >= 0.0 else -1.0
    dx_buccal = axis[0] * buccal_sign
    dz_abs = abs(axis[2])
    # Positive angle = crown tipped buccally relative to root
    inclination_deg = float(np.rad2deg(np.arctan2(dx_buccal, max(dz_abs, 1e-6))))

    return MolarGeometry(
        fdi=fdi,
        crown_center_mm=(float(crown_c[0]), float(crown_c[1]), float(crown_c[2])),
        furcation_cr_mm=(float(cr_c[0]), float(cr_c[1]), float(cr_c[2])),
        apex_center_mm=(float(apex_c[0]), float(apex_c[1]), float(apex_c[2])),
        long_axis_unit=(float(axis[0]), float(axis[1]), float(axis[2])),
        buccolingual_inclination_deg=inclination_deg,
        voxel_count=int(len(zyx)),
    )


def _measure_jaw_basal_width(
    sitk_img: sitk.Image,
    label_arr: np.ndarray,
    jaw_label_id: int,
    left_molar: MolarGeometry,
    right_molar: MolarGeometry,
    y_band_mm: float = 4.0,
    z_band_mm: float = 4.0,
) -> Optional[Tuple[float, Tuple[float, float, float], Tuple[float, float, float]]]:
    """Measure bilateral outer cortical bone width (mm) at the first molar root/CR level."""
    zyx = np.argwhere(label_arr == jaw_label_id)
    if len(zyx) < 200:
        return None

    pts = _voxels_to_physical_mm(sitk_img, zyx)

    # Coronal plane Y and vertical level Z anchored at first molar CR/furcation midpoint
    target_y = 0.5 * (left_molar.furcation_cr_mm[1] + right_molar.furcation_cr_mm[1])
    target_z = 0.5 * (left_molar.furcation_cr_mm[2] + right_molar.furcation_cr_mm[2])

    slab = pts[
        (np.abs(pts[:, 1] - target_y) <= y_band_mm)
        & (np.abs(pts[:, 2] - target_z) <= z_band_mm)
    ]
    if len(slab) < 20:
        return None

    # Use 1st and 99th percentile along X to reject isolated noise spikes
    x_low = float(np.percentile(slab[:, 0], 1))
    x_high = float(np.percentile(slab[:, 0], 99))

    pt_low = (x_low, target_y, target_z)
    pt_high = (x_high, target_y, target_z)
    width_mm = abs(x_high - x_low)
    return width_mm, pt_low, pt_high


def analyze_transverse_from_labels(
    label_nifti_path: Union[str, Path, sitk.Image],
    case_id: Optional[str] = None,
) -> TransverseAnalysisResult:
    """Run Yonsei & Penn CBCT transverse discrepancy analysis from a Dental_017 label volume."""
    if isinstance(label_nifti_path, sitk.Image):
        sitk_img = label_nifti_path
        cid = case_id or "cbct_case"
    else:
        path = Path(label_nifti_path)
        if not path.is_file():
            raise FileNotFoundError(f"Label NIfTI not found: {path}")
        sitk_img = sitk.ReadImage(str(path))
        cid = case_id or path.name.replace("_labels.nii.gz", "").replace(".nii.gz", "")

    arr = sitk.GetArrayFromImage(sitk_img)
    warnings: List[str] = []

    # Estimate arch midline X from all detected teeth (labels 11..42)
    teeth_zyx = np.argwhere((arr >= 11) & (arr <= 42))
    if len(teeth_zyx) == 0:
        raise ValueError("No FDI tooth labels (11..42) found in segmentation volume.")
    teeth_pts = _voxels_to_physical_mm(sitk_img, teeth_zyx)
    arch_center_x = float(np.median(teeth_pts[:, 0]))

    molar_specs = [
        (16, LABEL_FDI_16, True),
        (26, LABEL_FDI_26, True),
        (36, LABEL_FDI_36, False),
        (46, LABEL_FDI_46, False),
    ]
    molars: Dict[int, MolarGeometry] = {}
    for fdi, lid, is_upper in molar_specs:
        geom = _compute_molar_geometry(sitk_img, arr, lid, fdi, is_upper, arch_center_x)
        if geom is None:
            warnings.append(f"First molar FDI {fdi} not detected or too small (<100 voxels).")
        else:
            molars[fdi] = geom

    mx_cr = md_cr = yonsei_diff = None
    mx_crown = md_crown = crown_diff = None
    mx_basal = md_basal = penn_diff = None
    mx_basal_pts = md_basal_pts = None

    if 16 in molars and 26 in molars:
        m16, m26 = molars[16], molars[26]
        mx_cr = float(np.linalg.norm(np.array(m16.furcation_cr_mm) - np.array(m26.furcation_cr_mm)))
        mx_crown = float(np.linalg.norm(np.array(m16.crown_center_mm) - np.array(m26.crown_center_mm)))
        res_mx = _measure_jaw_basal_width(sitk_img, arr, LABEL_UPPER_JAW, m26, m16)
        if res_mx is not None:
            mx_basal, p1, p2 = res_mx
            mx_basal_pts = (p1, p2)
        else:
            warnings.append("Could not measure maxillary basal bone width at first molar level.")

    if 36 in molars and 46 in molars:
        m36, m46 = molars[36], molars[46]
        md_cr = float(np.linalg.norm(np.array(m36.furcation_cr_mm) - np.array(m46.furcation_cr_mm)))
        md_crown = float(np.linalg.norm(np.array(m36.crown_center_mm) - np.array(m46.crown_center_mm)))
        res_md = _measure_jaw_basal_width(sitk_img, arr, LABEL_LOWER_JAW, m36, m46)
        if res_md is not None:
            md_basal, p1, p2 = res_md
            md_basal_pts = (p1, p2)
        else:
            warnings.append("Could not measure mandibular basal bone width at first molar level.")

    if mx_cr is not None and md_cr is not None:
        yonsei_diff = mx_cr - md_cr
    if mx_crown is not None and md_crown is not None:
        crown_diff = mx_crown - md_crown
    if mx_basal is not None and md_basal is not None:
        penn_diff = mx_basal - md_basal

    # Clinical interpretation notes (non-diagnostic research reference)
    interp: List[str] = []
    if yonsei_diff is not None:
        if yonsei_diff < -2.26:
            interp.append(
                f"Yonsei CR diff ({yonsei_diff:.2f} mm) < -2.26 mm: "
                "suggests maxillary transverse deficiency relative to mandible."
            )
        elif yonsei_diff > 1.48:
            interp.append(
                f"Yonsei CR diff ({yonsei_diff:.2f} mm) > +1.48 mm: "
                "maxillary molar CR width exceeds mandibular norm."
            )
        else:
            interp.append(
                f"Yonsei CR diff ({yonsei_diff:.2f} mm) within normative range (-0.39 +/- 1.87 mm)."
            )

    if penn_diff is not None:
        if penn_diff < 3.0:
            interp.append(
                f"Penn basal bone diff ({penn_diff:.2f} mm) < +3.0 mm: "
                "indicates skeletal maxillary constriction (norm ~ +5.0 mm)."
            )
        else:
            interp.append(
                f"Penn basal bone diff ({penn_diff:.2f} mm) indicates adequate maxillary basal width."
            )

    upper_incs = [molars[f].buccolingual_inclination_deg for f in (16, 26) if f in molars]
    lower_incs = [molars[f].buccolingual_inclination_deg for f in (36, 46) if f in molars]
    if upper_incs and lower_incs:
        avg_u = float(np.mean(upper_incs))
        avg_l = float(np.mean(lower_incs))
        if avg_u > 12.0 or avg_l < -12.0:
            interp.append(
                f"Dental compensation pattern noted (upper molar buccal tilt avg {avg_u:.1f} deg, "
                f"lower molar tilt avg {avg_l:.1f} deg)."
            )

    return TransverseAnalysisResult(
        case_id=cid,
        mx_cr_width_mm=mx_cr,
        md_cr_width_mm=md_cr,
        yonsei_diff_mm=yonsei_diff,
        mx_basal_width_mm=mx_basal,
        md_basal_width_mm=md_basal,
        penn_diff_mm=penn_diff,
        mx_crown_width_mm=mx_crown,
        md_crown_width_mm=md_crown,
        crown_diff_mm=crown_diff,
        mx_basal_points_mm=mx_basal_pts,
        md_basal_points_mm=md_basal_pts,
        molars=molars,
        clinical_interpretation=interp,
        warnings=warnings,
    )
