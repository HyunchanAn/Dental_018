"""Unit tests for Dental_018 3D transverse and 3D cephalometric calculations."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from src.cephalometry_3d import compute_3d_cephalometry
from src.transverse import (
    LABEL_FDI_16,
    LABEL_FDI_26,
    LABEL_FDI_36,
    LABEL_FDI_46,
    LABEL_LOWER_JAW,
    LABEL_UPPER_JAW,
    analyze_transverse_from_labels,
)


def _make_synthetic_dental_label_volume() -> sitk.Image:
    """Create a 1.0 mm isotropic synthetic 3D label volume with known molar/jaw widths.

    - Upper first molars (16, 26): X = 25 mm & 75 mm -> Mx CR width = 50.0 mm
    - Lower first molars (46, 36): X = 24 mm & 76 mm -> Md CR width = 52.0 mm
    - Upper jaw basal cortex: X in [18, 82] -> Mx basal width ~ 64.0 mm
    - Lower jaw basal cortex: X in [20, 80] -> Md basal width ~ 60.0 mm
    """
    arr = np.zeros((100, 100, 100), dtype=np.uint8)
    # Upper jaw slab around Z=[52..68], Y=[42..58], X=[18..82]
    arr[52:69, 42:59, 18:83] = LABEL_UPPER_JAW
    # Lower jaw slab around Z=[20..36], Y=[42..58], X=[20..80]
    arr[20:37, 42:59, 20:81] = LABEL_LOWER_JAW

    # Upper right (16) and upper left (26) vertical cylinders
    arr[44:64, 46:55, 22:29] = LABEL_FDI_16   # center X = 25
    arr[44:64, 46:55, 72:79] = LABEL_FDI_26   # center X = 75
    # Lower right (46) and lower left (36) vertical cylinders
    arr[24:44, 46:55, 21:28] = LABEL_FDI_46   # center X = 24
    arr[24:44, 46:55, 73:80] = LABEL_FDI_36   # center X = 76

    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 1.0))
    img.SetOrigin((0.0, 0.0, 0.0))
    return img


def test_transverse_widths_and_inclinations_on_synthetic_volume():
    img = _make_synthetic_dental_label_volume()
    res = analyze_transverse_from_labels(img, case_id="synth_transverse")

    assert res.mx_cr_width_mm == pytest.approx(50.0, abs=0.5)
    assert res.md_cr_width_mm == pytest.approx(52.0, abs=0.5)
    assert res.yonsei_diff_mm == pytest.approx(-2.0, abs=0.5)

    assert res.mx_basal_width_mm == pytest.approx(64.0, abs=2.0)
    assert res.md_basal_width_mm == pytest.approx(60.0, abs=2.0)
    assert res.penn_diff_mm == pytest.approx(4.0, abs=2.5)

    for fdi in (16, 26, 36, 46):
        assert abs(res.molars[fdi].buccolingual_inclination_deg) < 2.0


def test_3d_cephalometry_class_ii_and_asymmetry():
    # Construct canonical 3D landmarks (X=Right-Left, Y=Anterior-Posterior, Z=Inferior-Superior)
    lms = {
        "S": (0.0, 0.0, 80.0),
        "N": (0.0, 70.0, 80.0),
        "A": (0.0, 62.0, 25.0),
        "B": (0.0, 46.0, -10.0),
        "Po_L": (-55.0, -5.0, 65.0),
        "Po_R": (55.0, -5.0, 65.0),
        "Or_L": (-30.0, 65.0, 65.0),
        "Or_R": (30.0, 65.0, 65.0),
        "Go_L": (-45.0, 0.0, 10.0),
        "Go_R": (45.0, 0.0, 12.0),
        "Me": (3.5, 55.0, -25.0),
    }
    res = compute_3d_cephalometry(lms, case_id="synth_ceph")

    assert res.sna_deg is not None and 75.0 < res.sna_deg < 90.0
    assert res.snb_deg is not None and 70.0 < res.snb_deg < 85.0
    assert res.anb_deg is not None and res.anb_deg > 4.0
    assert res.skeletal_class == "Skeletal Class II"
    assert res.fma_deg is not None and 20.0 < res.fma_deg < 45.0
    assert res.menton_deviation_mm == pytest.approx(3.5, abs=0.1)
    assert res.gonion_vertical_diff_mm == pytest.approx(2.0, abs=0.1)
