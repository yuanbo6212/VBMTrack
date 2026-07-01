#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fixed evaluator for RGBT234 txt tracking results.

Key fixes:
1) Prefer visible.txt / infrared.txt as GT, never init.txt unless explicitly requested.
2) Handle the common case: pred has N-1 lines while GT has N lines (drop first GT frame).
3) Output both raw [0,1] and percentage [0,100] metrics.
4) Save per-sequence csv optionally.

Usage:
python eval_rgbt234.py 
  --results_dir /path/to/project/output/test/tracking_results/cstrack_vbm_full/RGBT234_ep0040 
  --dataset_dir /path/to/data/RGBT234/RGB_T234 
  --gt_file visible.txt
"""

from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np


DEFAULT_GT_PRIORITY = [
    "visible.txt",
    "infrared.txt",
    "groundtruth_rect.txt",
    "groundtruth.txt",
    "gt.txt",
    "groundTruth_v.txt",
    "groundTruth_i.txt",
    "init.txt",
]

RESOLVE_SEQ_NAME_SUFFIXES = ["", "_001", "_v", "_i", "_visible", "_infrared"]


def read_txt_boxes(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip().replace("\ufeff", "")
            if not line:
                continue
            line = line.replace("\t", ",").replace(" ", ",")
            parts = [p for p in line.split(",") if p != ""]
            vals = []
            for p in parts:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals = []
                    break
            if len(vals) >= 4:
                rows.append(vals[:4])
    if not rows:
        raise ValueError(f"No valid boxes parsed from {path}")
    return np.asarray(rows, dtype=np.float64)


def xywh_to_cxcy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty((boxes.shape[0], 2), dtype=np.float64)
    out[:, 0] = boxes[:, 0] + (boxes[:, 2] - 1) / 2.0
    out[:, 1] = boxes[:, 1] + (boxes[:, 3] - 1) / 2.0
    return out


def center_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pc = xywh_to_cxcy(pred)
    gc = xywh_to_cxcy(gt)
    return np.linalg.norm(pc - gc, axis=1)


def iou_xywh(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    px1 = pred[:, 0]
    py1 = pred[:, 1]
    px2 = pred[:, 0] + pred[:, 2]
    py2 = pred[:, 1] + pred[:, 3]

    gx1 = gt[:, 0]
    gy1 = gt[:, 1]
    gx2 = gt[:, 0] + gt[:, 2]
    gy2 = gt[:, 1] + gt[:, 3]

    ix1 = np.maximum(px1, gx1)
    iy1 = np.maximum(py1, gy1)
    ix2 = np.minimum(px2, gx2)
    iy2 = np.minimum(py2, gy2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    p_area = np.maximum(0.0, pred[:, 2]) * np.maximum(0.0, pred[:, 3])
    g_area = np.maximum(0.0, gt[:, 2]) * np.maximum(0.0, gt[:, 3])
    union = p_area + g_area - inter

    out = np.zeros_like(inter, dtype=np.float64)
    valid = union > 0
    out[valid] = inter[valid] / union[valid]
    return out


def success_auc(ious: np.ndarray) -> Tuple[float, np.ndarray]:
    thresholds = np.arange(0.0, 1.0001, 0.05)
    curve = np.array([(ious >= thr).mean() for thr in thresholds], dtype=np.float64)
    return float(curve.mean()), curve


def precision_at_20(center_errors: np.ndarray) -> float:
    return float((center_errors <= 20.0).mean())


def infer_seq_dir_from_result_name(result_stem: str, dataset_dir: Path) -> Optional[Path]:
    p = dataset_dir / result_stem
    if p.is_dir():
        return p

    for suf in RESOLVE_SEQ_NAME_SUFFIXES[1:]:
        if result_stem.endswith(suf):
            cand = dataset_dir / result_stem[: -len(suf)]
            if cand.is_dir():
                return cand

    exact = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.lower() == result_stem.lower()]
    if len(exact) == 1:
        return exact[0]

    prefix = [d for d in dataset_dir.iterdir() if d.is_dir() and result_stem.lower().startswith(d.name.lower())]
    if len(prefix) == 1:
        return prefix[0]

    return None


def find_gt(seq_dir: Path, gt_file: str = "") -> Path:
    if gt_file:
        p = seq_dir / gt_file
        if not p.exists():
            raise FileNotFoundError(f"Specified gt_file not found: {p}")
        return p

    for name in DEFAULT_GT_PRIORITY:
        p = seq_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No GT txt found in {seq_dir}")


def valid_mask(gt: np.ndarray) -> np.ndarray:
    return (gt[:, 2] > 0) & (gt[:, 3] > 0) & (gt[:, 0] >= 0) & (gt[:, 1] >= 0)


def align_lengths(pred: np.ndarray, gt: np.ndarray, gt_file_name: str, strict: bool = False):
    """
    Preferred align strategy:
    - if len(pred) == len(gt): use directly
    - if len(pred) == len(gt) - 1: assume tracker output starts from frame 2, drop gt[0]
    - else if strict: fail
    - else truncate to shortest
    """
    if pred.shape[0] == gt.shape[0]:
        return pred, gt, "same_length"

    if pred.shape[0] == gt.shape[0] - 1:
        return pred, gt[1:], "drop_first_gt"

    # Very suspicious: init.txt often has one line only
    if gt_file_name.lower() == "init.txt":
        raise ValueError("GT resolved to init.txt, which is unsafe for full-sequence evaluation. Use --gt_file visible.txt")

    if strict:
        raise ValueError(f"Length mismatch: pred={pred.shape[0]}, gt={gt.shape[0]}")

    n = min(pred.shape[0], gt.shape[0])
    return pred[:n], gt[:n], "truncate_min"


def evaluate_one(result_file: Path, dataset_dir: Path, gt_file: str = "", strict: bool = False) -> Dict[str, float]:
    seq_dir = infer_seq_dir_from_result_name(result_file.stem, dataset_dir)
    if seq_dir is None:
        raise FileNotFoundError(f"Cannot match result file {result_file.name} to a sequence under {dataset_dir}")

    gt_path = find_gt(seq_dir, gt_file=gt_file)
    pred = read_txt_boxes(result_file)
    gt = read_txt_boxes(gt_path)
    pred, gt, align_mode = align_lengths(pred, gt, gt_path.name, strict=strict)

    mask = valid_mask(gt)
    if mask.sum() == 0:
        raise ValueError(f"No valid GT frames in {gt_path}")

    pred = pred[mask]
    gt = gt[mask]

    ce = center_error(pred, gt)
    ious = iou_xywh(pred, gt)

    mpr = precision_at_20(ce)
    msr, _ = success_auc(ious)

    return {
        "sequence": seq_dir.name,
        "gt_file": gt_path.name,
        "align_mode": align_mode,
        "frames_used": int(len(gt)),
        "mpr": float(mpr),
        "msr": float(msr),
    }


def main():
    parser = argparse.ArgumentParser("Fixed RGBT234 evaluator")
    parser.add_argument("--results_dir", type=str, required=True, help="Directory containing result txt files")
    parser.add_argument("--dataset_dir", type=str, required=True, help="RGBT234 root directory")
    parser.add_argument("--gt_file", type=str, default="visible.txt",
                        help="GT file name to use inside each sequence folder, default: visible.txt")
    parser.add_argument("--save_csv", type=str, default="", help="Optional csv output path")
    parser.add_argument("--strict_len", action="store_true", help="Fail on pred/gt length mismatch")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    dataset_dir = Path(args.dataset_dir)

    if not results_dir.is_dir():
        print(f"[ERROR] results_dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)
    if not dataset_dir.is_dir():
        print(f"[ERROR] dataset_dir not found: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    result_files = sorted(results_dir.glob("*.txt"))
    if not result_files:
        print(f"[ERROR] No txt results found in {results_dir}", file=sys.stderr)
        sys.exit(1)

    per_seq = []
    failed = []

    for rf in result_files:
        try:
            met = evaluate_one(rf, dataset_dir, gt_file=args.gt_file, strict=args.strict_len)
            per_seq.append(met)
            print(
                f"[OK] {met['sequence']:<25} "
                f"GT={met['gt_file']:<12} "
                f"align={met['align_mode']:<12} "
                f"frames={met['frames_used']:<5d} "
                f"MPR={met['mpr']:.4f} MSR={met['msr']:.4f}"
            )
        except Exception as e:
            failed.append((rf.name, str(e)))
            print(f"[FAIL] {rf.name}: {e}")

    if not per_seq:
        print("[ERROR] No sequence evaluated successfully.", file=sys.stderr)
        sys.exit(2)

    mean_mpr = float(np.mean([x["mpr"] for x in per_seq]))
    mean_msr = float(np.mean([x["msr"] for x in per_seq]))

    print("\n================ Fixed RGBT234 Evaluation ================")
    print(f"Evaluated sequences : {len(per_seq)}")
    print(f"Failed sequences    : {len(failed)}")
    print(f"MPR (raw)           : {mean_mpr:.4f}")
    print(f"MSR (raw)           : {mean_msr:.4f}")
    print(f"MPR (%)             : {mean_mpr * 100:.2f}")
    print(f"MSR (%)             : {mean_msr * 100:.2f}")
    print("=========================================================\n")

    if args.save_csv:
        save_csv = Path(args.save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with save_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sequence", "gt_file", "align_mode", "frames_used", "mpr", "msr"])
            writer.writeheader()
            for row in per_seq:
                writer.writerow(row)
            writer.writerow({
                "sequence": "__MEAN__",
                "gt_file": args.gt_file,
                "align_mode": "",
                "frames_used": sum(x["frames_used"] for x in per_seq),
                "mpr": mean_mpr,
                "msr": mean_msr,
            })
        print(f"Saved csv to: {save_csv}")

    if failed:
        print("Failed list:")
        for name, err in failed:
            print(f"  - {name}: {err}")


if __name__ == "__main__":
    main()
