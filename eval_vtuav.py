#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust evaluator for VTUAV txt tracking results.

Designed to support both of the following dataset layouts:
1) Flattened layout:
   dataset_dir/
     test_ST_013_pedestrian_019/
       rgb/
       ir/
       rgb.txt
       ir.txt
2) Nested extracted layout:
   dataset_dir/
     test_ST_013/
       pedestrian_019/
         rgb/
         ir/
         rgb.txt
         ir.txt

Key features:
1) Supports both rgb.txt and ir.txt as GT.
2) Handles the common case pred has N-1 lines while GT has N lines.
3) Automatically matches result names such as test_ST_013_pedestrian_019.txt.
4) Recursively scans VTUAV sequence folders under dataset_dir.
5) Outputs both raw [0,1] and percentage [0,100] metrics.

Usage examples:
python eval_vtuav.py \
  --results_dir /path/to/project/output/test/tracking_results/cstrack_vbm_sota_full/VTUAV_ST_ep0080 \
  --dataset_dir /path/to/data/VTUAV/processed/test_ST \
  --gt_file rgb.txt

python eval_vtuav.py \
  --results_dir /path/to/project/output/test/tracking_results/cstrack_vbm_sota_full/VTUAV_LT_ep0080 \
  --dataset_dir /path/to/data/VTUAV/extracted \
  --gt_file ir.txt
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


PACK_RE = re.compile(r"^(train|test)_(ST|LT)_\d+$", re.IGNORECASE)
DEFAULT_GT_PRIORITY = ["rgb.txt", "ir.txt", "visible.txt", "infrared.txt", "init.txt"]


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


def normalized_precision_auc(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Target-size normalized precision AUC.

    The center error is normalized by sqrt(w_gt * h_gt), then averaged over
    thresholds in [0, 0.5]. This makes the score less biased by target scale
    than the fixed 20-pixel precision.
    """
    ce = center_error(pred, gt)
    norm = np.sqrt(np.maximum(gt[:, 2] * gt[:, 3], 1.0))
    nce = ce / norm
    thresholds = np.arange(0.0, 0.5001, 0.01)
    curve = np.array([(nce <= thr).mean() for thr in thresholds], dtype=np.float64)
    return float(curve.mean())


def valid_mask(gt: np.ndarray) -> np.ndarray:
    return (gt[:, 2] > 0) & (gt[:, 3] > 0) & (gt[:, 0] >= 0) & (gt[:, 1] >= 0)


def align_lengths(pred: np.ndarray, gt: np.ndarray, gt_file_name: str, strict: bool = False):
    if pred.shape[0] == gt.shape[0]:
        return pred, gt, "same_length"

    if pred.shape[0] == gt.shape[0] - 1:
        return pred, gt[1:], "drop_first_gt"

    if gt_file_name.lower() == "init.txt":
        raise ValueError("GT resolved to init.txt, which is unsafe for full-sequence evaluation.")

    if strict:
        raise ValueError(f"Length mismatch: pred={pred.shape[0]}, gt={gt.shape[0]}")

    n = min(pred.shape[0], gt.shape[0])
    return pred[:n], gt[:n], "truncate_min"


def is_sequence_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "rgb").is_dir()
        and (path / "ir").is_dir()
        and any((path / name).exists() for name in ("rgb.txt", "ir.txt"))
    )


def discover_sequence_dirs(dataset_dir: Path) -> List[Path]:
    seq_dirs: List[Path] = []
    if is_sequence_dir(dataset_dir):
        return [dataset_dir]

    for path in dataset_dir.rglob("*"):
        if is_sequence_dir(path):
            seq_dirs.append(path)
    return sorted(seq_dirs)


def build_aliases(seq_dir: Path, dataset_dir: Path) -> List[str]:
    aliases = set()
    aliases.add(seq_dir.name.lower())

    try:
        rel_parts = seq_dir.relative_to(dataset_dir).parts
    except ValueError:
        rel_parts = (seq_dir.name,)

    if rel_parts:
        aliases.add("_".join(rel_parts).lower())

    if len(rel_parts) >= 2 and PACK_RE.match(rel_parts[-2]):
        aliases.add(f"{rel_parts[-2]}_{rel_parts[-1]}".lower())

    for idx, part in enumerate(rel_parts):
        if PACK_RE.match(part) and idx + 1 < len(rel_parts):
            aliases.add(f"{part}_{rel_parts[idx + 1]}".lower())

    return sorted(aliases)


def build_sequence_index(dataset_dir: Path) -> Dict[str, Path]:
    seq_dirs = discover_sequence_dirs(dataset_dir)
    if not seq_dirs:
        raise FileNotFoundError(f"No VTUAV sequence folders found under {dataset_dir}")

    seq_index: Dict[str, Path] = {}
    for seq_dir in seq_dirs:
        for alias in build_aliases(seq_dir, dataset_dir):
            seq_index.setdefault(alias, seq_dir)
    return seq_index


def infer_seq_dir_from_result_name(result_stem: str, seq_index: Dict[str, Path]) -> Optional[Path]:
    stem = result_stem.lower()
    if stem in seq_index:
        return seq_index[stem]

    exact = [path for alias, path in seq_index.items() if alias == stem]
    if len(exact) == 1:
        return exact[0]

    suffix = [path for alias, path in seq_index.items() if stem.endswith(alias)]
    suffix = list(dict.fromkeys(suffix))
    if len(suffix) == 1:
        return suffix[0]

    prefix = [path for alias, path in seq_index.items() if alias.endswith(stem)]
    prefix = list(dict.fromkeys(prefix))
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


def evaluate_one(result_file: Path, seq_index: Dict[str, Path], gt_file: str = "", strict: bool = False) -> Dict[str, float]:
    seq_dir = infer_seq_dir_from_result_name(result_file.stem, seq_index)
    if seq_dir is None:
        raise FileNotFoundError(f"Cannot match result file {result_file.name} to any VTUAV sequence")

    gt_path = find_gt(seq_dir, gt_file=gt_file)
    pred = read_txt_boxes(result_file)
    gt = read_txt_boxes(gt_path)
    pred, gt, align_mode = align_lengths(pred, gt, gt_path.name, strict=strict)

    mask = valid_mask(gt)
    if mask.sum() == 0:
        raise ValueError(f"No valid GT frames in {gt_path}")

    zero_pred_mask = (pred[:, 2] <= 0) | (pred[:, 3] <= 0) | np.all(np.isclose(pred, 0.0), axis=1)
    pred = pred[mask]
    gt = gt[mask]
    zero_pred_frames = int(zero_pred_mask[mask].sum())

    ce = center_error(pred, gt)
    ious = iou_xywh(pred, gt)

    mpr = precision_at_20(ce)
    npr = normalized_precision_auc(pred, gt)
    msr, _ = success_auc(ious)

    return {
        "sequence": seq_dir.name,
        "gt_file": gt_path.name,
        "align_mode": align_mode,
        "frames_used": int(len(gt)),
        "zero_pred_frames": zero_pred_frames,
        "mpr": float(mpr),
        "npr": float(npr),
        "msr": float(msr),
    }


def main():
    parser = argparse.ArgumentParser("VTUAV evaluator")
    parser.add_argument("--results_dir", type=str, required=True, help="Directory containing result txt files")
    parser.add_argument("--dataset_dir", type=str, required=True, help="VTUAV root, processed root, or extracted root")
    parser.add_argument("--gt_file", type=str, default="rgb.txt", help="GT file name inside each sequence folder")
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

    seq_index = build_sequence_index(dataset_dir)
    print(f"[INFO] Discovered {len(set(seq_index.values()))} VTUAV sequence folders under {dataset_dir}")

    per_seq = []
    failed = []

    for rf in result_files:
        try:
            met = evaluate_one(rf, seq_index, gt_file=args.gt_file, strict=args.strict_len)
            per_seq.append(met)
            print(
                f"[OK] {met['sequence']:<30} "
                f"GT={met['gt_file']:<8} "
                f"align={met['align_mode']:<12} "
                f"frames={met['frames_used']:<5d} "
                f"zero_pred={met['zero_pred_frames']:<4d} "
                f"MPR={met['mpr']:.4f} NPR={met['npr']:.4f} MSR={met['msr']:.4f}"
            )
        except Exception as e:
            failed.append((rf.name, str(e)))
            print(f"[FAIL] {rf.name}: {e}")

    if not per_seq:
        print("[ERROR] No sequence evaluated successfully.", file=sys.stderr)
        sys.exit(2)

    mean_mpr = float(np.mean([x["mpr"] for x in per_seq]))
    mean_npr = float(np.mean([x["npr"] for x in per_seq]))
    mean_msr = float(np.mean([x["msr"] for x in per_seq]))
    total_zero_pred = int(sum(x["zero_pred_frames"] for x in per_seq))

    print("\n================== VTUAV Evaluation ==================")
    print(f"Evaluated sequences : {len(per_seq)}")
    print(f"Failed sequences    : {len(failed)}")
    print(f"Zero/invalid preds  : {total_zero_pred}")
    print(f"MPR (raw)           : {mean_mpr:.4f}")
    print(f"NPR (raw)           : {mean_npr:.4f}")
    print(f"MSR (raw)           : {mean_msr:.4f}")
    print(f"MPR (%)             : {mean_mpr * 100:.2f}")
    print(f"NPR (%)             : {mean_npr * 100:.2f}")
    print(f"MSR (%)             : {mean_msr * 100:.2f}")
    print("======================================================\n")

    if args.save_csv:
        save_csv = Path(args.save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        with save_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sequence", "gt_file", "align_mode", "frames_used", "zero_pred_frames", "mpr", "npr", "msr"])
            writer.writeheader()
            for row in per_seq:
                writer.writerow(row)
            writer.writerow({
                "sequence": "__MEAN__",
                "gt_file": args.gt_file,
                "align_mode": "",
                "frames_used": sum(x["frames_used"] for x in per_seq),
                "zero_pred_frames": total_zero_pred,
                "mpr": mean_mpr,
                "npr": mean_npr,
                "msr": mean_msr,
            })
        print(f"Saved csv to: {save_csv}")

    if failed:
        print("Failed list:")
        for name, err in failed:
            print(f"  - {name}: {err}")


if __name__ == "__main__":
    main()
