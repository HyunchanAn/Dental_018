"""Clinical verification visualization for CBCT 3D transverse measurements."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from .transverse import TransverseAnalysisResult


def _physical_to_index_zyx(sitk_img: sitk.Image, pt_xyz: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Convert physical XYZ (mm) coordinate to continuous ZYX voxel index."""
    idx_xyz = sitk_img.TransformPhysicalPointToContinuousIndex(pt_xyz)
    return float(idx_xyz[2]), float(idx_xyz[1]), float(idx_xyz[0])


def export_transverse_coronal_qa(
    cbct_nifti_path: Union[str, Path],
    label_nifti_path: Union[str, Path],
    result: TransverseAnalysisResult,
    output_path: Union[str, Path],
    window_center: float = 500.0,
    window_width: float = 3500.0,
) -> Path:
    """Render coronal CBCT slice at first molar plane with Yonsei/Penn measurement overlays."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cbct_img = sitk.ReadImage(str(cbct_nifti_path))
    lbl_img = sitk.ReadImage(str(label_nifti_path))
    arr = sitk.GetArrayFromImage(cbct_img)
    lbl = sitk.GetArrayFromImage(lbl_img)

    # Pick coronal Y index at average first molar CR position
    molar_ys = [
        _physical_to_index_zyx(cbct_img, m.furcation_cr_mm)[1]
        for m in result.molars.values()
    ]
    cy = int(round(np.mean(molar_ys))) if molar_ys else arr.shape[1] // 2
    cy = int(np.clip(cy, 0, arr.shape[1] - 1))

    cor_img = arr[:, cy, :]
    cor_lbl = lbl[:, cy, :]

    low = window_center - window_width / 2.0
    high = window_center + window_width / 2.0
    norm_img = np.clip((cor_img.astype(np.float32) - low) / max(high - low, 1e-6), 0.0, 1.0)

    sx, _, sz = cbct_img.GetSpacing()
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.imshow(norm_img, cmap="gray", aspect=sz / sx, origin="lower")

    # Subtle jaw & molar mask overlay
    overlay = np.zeros((*cor_lbl.shape, 4), dtype=np.float32)
    overlay[cor_lbl == 2] = [0.2, 0.85, 0.35, 0.22]  # maxilla green
    overlay[cor_lbl == 1] = [0.2, 0.75, 0.95, 0.22]  # mandible cyan
    for lid in (16, 24, 32, 40):
        overlay[cor_lbl == lid] = [0.98, 0.55, 0.15, 0.35]  # first molars orange
    ax.imshow(overlay, aspect=sz / sx, origin="lower")

    # Draw Yonsei CR width lines
    if 16 in result.molars and 26 in result.molars:
        z1, _, x1 = _physical_to_index_zyx(cbct_img, result.molars[16].furcation_cr_mm)
        z2, _, x2 = _physical_to_index_zyx(cbct_img, result.molars[26].furcation_cr_mm)
        ax.plot([x1, x2], [z1, z2], color="#facc15", linewidth=2.0, marker="o", markersize=5,
                label=f"Mx CR (Yonsei): {result.mx_cr_width_mm:.2f} mm")

    if 36 in result.molars and 46 in result.molars:
        z1, _, x1 = _physical_to_index_zyx(cbct_img, result.molars[46].furcation_cr_mm)
        z2, _, x2 = _physical_to_index_zyx(cbct_img, result.molars[36].furcation_cr_mm)
        ax.plot([x1, x2], [z1, z2], color="#38bdf8", linewidth=2.0, marker="o", markersize=5,
                label=f"Md CR (Yonsei): {result.md_cr_width_mm:.2f} mm")

    # Draw Penn basal bone width lines
    if result.mx_basal_points_mm is not None:
        z1, _, x1 = _physical_to_index_zyx(cbct_img, result.mx_basal_points_mm[0])
        z2, _, x2 = _physical_to_index_zyx(cbct_img, result.mx_basal_points_mm[1])
        ax.plot([x1, x2], [z1, z2], color="#4ade80", linewidth=1.8, linestyle="--", marker="s", markersize=4,
                label=f"Mx Basal (Penn): {result.mx_basal_width_mm:.2f} mm")

    if result.md_basal_points_mm is not None:
        z1, _, x1 = _physical_to_index_zyx(cbct_img, result.md_basal_points_mm[0])
        z2, _, x2 = _physical_to_index_zyx(cbct_img, result.md_basal_points_mm[1])
        ax.plot([x1, x2], [z1, z2], color="#f472b6", linewidth=1.8, linestyle="--", marker="s", markersize=4,
                label=f"Md Basal (Penn): {result.md_basal_width_mm:.2f} mm")

    # Draw molar long axes (apex -> crown)
    for fdi, m in result.molars.items():
        za, _, xa = _physical_to_index_zyx(cbct_img, m.apex_center_mm)
        zc, _, xc = _physical_to_index_zyx(cbct_img, m.crown_center_mm)
        ax.plot([xa, xc], [za, zc], color="#ef4444", linewidth=1.6)
        ax.text(xc, zc, f"{fdi} ({m.buccolingual_inclination_deg:+.1f}°)", color="white", fontsize=7.5,
                bbox=dict(facecolor="#0f172a", alpha=0.65, edgecolor="none", pad=1.2))

    title = (
        f"{result.case_id} | Coronal Y={cy} | "
        f"Yonsei Diff={result.yonsei_diff_mm:+.2f} mm | Penn Diff={result.penn_diff_mm:+.2f} mm"
        if (result.yonsei_diff_mm is not None and result.penn_diff_mm is not None)
        else f"{result.case_id} | Coronal Transverse QA (Y={cy})"
    )
    ax.set_title(title, color="white", fontsize=10, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower center", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(str(out), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
