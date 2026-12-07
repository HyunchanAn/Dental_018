"""Command-line interface for Dental_018 CBCT 3D orthodontic measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from .cephalometry_3d import compute_3d_cephalometry, load_landmarks_json
from .transverse import analyze_transverse_from_labels
from .viz_transverse import export_transverse_coronal_qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dental-018",
        description="CBCT 3D orthodontic transverse, sagittal, vertical, and asymmetry analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("transverse", help="Run Yonsei & Penn CBCT transverse discrepancy analysis.")
    p_tr.add_argument("--labels", required=True, help="Dental_017 multi-label NIfTI path.")
    p_tr.add_argument("--cbct", default=None, help="Optional CBCT NIfTI path for coronal QA visualization.")
    p_tr.add_argument("--case-id", default=None, help="Optional case identifier.")
    p_tr.add_argument("--output-dir", default=None, help="Output directory for JSON and QA PNG.")

    p_ceph = sub.add_parser("ceph3d", help="Run 3D cephalometric sagittal/vertical/asymmetry analysis.")
    p_ceph.add_argument("--landmarks", required=True, help="JSON file of 3D anatomical landmarks in mm.")
    p_ceph.add_argument("--case-id", default="cbct_case", help="Optional case identifier.")
    p_ceph.add_argument("--output-json", default=None, help="Optional output JSON path.")

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "transverse":
        res = analyze_transverse_from_labels(args.labels, case_id=args.case_id)
        payload = res.to_dict()
        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.cbct:
                qa_png = export_transverse_coronal_qa(
                    cbct_nifti_path=args.cbct,
                    label_nifti_path=args.labels,
                    result=res,
                    output_path=out_dir / f"{res.case_id}_transverse_qa.png",
                )
                payload["qa_image_path"] = str(qa_png)
            (out_dir / f"{res.case_id}_transverse.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "ceph3d":
        lms = load_landmarks_json(args.landmarks)
        res = compute_3d_cephalometry(lms, case_id=args.case_id)
        payload = res.to_dict()
        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
